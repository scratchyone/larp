// msbench: offscreen D3D12 microbench, mesh shaders vs VS-split, synthetic meshlet grid.
// No window, no swapchain, no files read. Writes msbench.csv in the working directory.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define __REQUIRED_RPCNDR_H_VERSION__ 475
#include <windows.h>
#include <tlhelp32.h>
#include <directx/d3d12.h>
#include <directx/d3dx12.h>
#include <dxguids/dxguids.h>
#include <dxgi1_6.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <chrono>

#include "build/shaders.inc"

#define CK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { fprintf(stderr, "FAIL 0x%08lx at %s:%d: %s\n", (unsigned long)hr_, __FILE__, __LINE__, #x); dieReason(); exit(2); } } while (0)

static ID3D12Device2* dev;
static void dieReason() {
  if (dev) { HRESULT r = dev->GetDeviceRemovedReason(); if (r != S_OK) fprintf(stderr, "device removed reason 0x%08lx\n", (unsigned long)r); }
}

static D3D12_CPU_DESCRIPTOR_HANDLE cpuStart(ID3D12DescriptorHeap* h) { D3D12_CPU_DESCRIPTOR_HANDLE r; h->GetCPUDescriptorHandleForHeapStart(&r); return r; }
static D3D12_RESOURCE_DESC descOf(ID3D12Resource* x) { D3D12_RESOURCE_DESC r; x->GetDesc(&r); return r; }
static bool g_native16 = true;
static const Blob* findBlob(const std::string& n) {
  if (!g_native16 && n.find("f16") != std::string::npos) return nullptr;
  for (auto& b : g_blobs) if (n == b.name) return &b;
  return nullptr;
}

static UINT W_RT = 3840, H_RT = 2160;
static UINT GRID_ROWS = 1000;       // meshlet strip rows
static UINT QUADS_X = 1860;         // grid width in quads
static int onlyK = 0; static std::string onlyW;

struct Rng { uint64_t s; uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 11); } uint32_t range(uint32_t lo, uint32_t hi) { return lo + next() % (hi - lo + 1); } };

struct Draw { UINT first, count; int pso; UINT ibStart, ibCount; };  // first/count in meshlets of that layout

struct Layout {   // one meshlet layout (L = 128 or 64)
  UINT L, meshlets;
  ID3D12Resource *hdr, *prim;
};

struct Geometry {  // per fill
  const char* name; UINT q128;  // quads per 128-meshlet
  Layout l128, l64;
  ID3D12Resource* ibPrebuilt; std::vector<UINT> meshletPrimStart; // compact prims prefix (128 layout)
  UINT totalPrims;
};

static ID3D12CommandQueue* queue;
static ID3D12Fence* fence; static UINT64 fenceVal; static HANDLE fenceEv;
static ID3D12CommandAllocator* alloc;
static ID3D12RootSignature *rsGfx, *rsCmp;
static ID3D12Resource *rt, *ds, *ibSplit, *rbQuery, *rbRt, *rbDs;
static ID3D12DescriptorHeap *rtvHeap, *dsvHeap;
static ID3D12QueryHeap *tsHeap, *statsHeap;
static bool stats1 = false;
static UINT64 tsFreq;

static void waitIdle() {
  CK(queue->Signal(fence, ++fenceVal));
  if (fence->GetCompletedValue() < fenceVal) { fence->SetEventOnCompletion(fenceVal, fenceEv); WaitForSingleObject(fenceEv, INFINITE); }
}

static ID3D12Resource* makeBuf(UINT64 size, D3D12_HEAP_TYPE ht, D3D12_RESOURCE_FLAGS fl = D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_COMMON) {
  CD3DX12_HEAP_PROPERTIES hp(ht); auto d = CD3DX12_RESOURCE_DESC::Buffer(size, fl);
  if (ht == D3D12_HEAP_TYPE_UPLOAD) st = D3D12_RESOURCE_STATE_GENERIC_READ;
  if (ht == D3D12_HEAP_TYPE_READBACK) st = D3D12_RESOURCE_STATE_COPY_DEST;
  ID3D12Resource* r; CK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r))); return r;
}

static ID3D12GraphicsCommandList6* newList() {
  ID3D12GraphicsCommandList6* l; CK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, IID_PPV_ARGS(&l))); return l;
}
static void runList(ID3D12GraphicsCommandList6* l) {
  ID3D12CommandList* ls[] = { l }; queue->ExecuteCommandLists(1, ls); waitIdle();
}

static ID3D12Resource* upload(const void* data, UINT64 size, D3D12_RESOURCE_STATES finalSt) {
  ID3D12Resource* up = makeBuf(size, D3D12_HEAP_TYPE_UPLOAD);
  void* p; CK(up->Map(0, nullptr, &p)); memcpy(p, data, size); up->Unmap(0, nullptr);
  ID3D12Resource* dst = makeBuf(size, D3D12_HEAP_TYPE_DEFAULT);
  CK(alloc->Reset()); auto l = newList();
  l->CopyBufferRegion(dst, 0, up, 0, size);
  auto b = CD3DX12_RESOURCE_BARRIER::Transition(dst, D3D12_RESOURCE_STATE_COPY_DEST, finalSt);
  l->ResourceBarrier(1, &b); CK(l->Close()); runList(l); l->Release(); up->Release();
  return dst;
}

// Build meshlet data for a layout: strips of q quads (2 rows of q+1 vertices), q*2 tris.
static Layout buildLayout(UINT L, UINT q, UINT perRow) {
  Layout lay{}; lay.L = L; lay.meshlets = perRow * GRID_ROWS;
  std::vector<uint32_t> hdr(lay.meshlets * 4), prim((size_t)lay.meshlets * L, 0);
  UINT g = 0;
  for (UINT r = 0; r < GRID_ROWS; r++) for (UINT c = 0; c < perRow; c++, g++) {
    UINT nv = 2 * (q + 1), np = 2 * q;
    hdr[g * 4 + 0] = c * q; hdr[g * 4 + 1] = r; hdr[g * 4 + 2] = nv; hdr[g * 4 + 3] = np;
    for (UINT i = 0; i < q; i++) {
      UINT a = 2 * i, b = 2 * i + 1, cc = 2 * i + 2, d = 2 * i + 3;
      prim[(size_t)g * L + 2 * i] = a | (b << 7) | (cc << 14);
      prim[(size_t)g * L + 2 * i + 1] = b | (d << 7) | (cc << 14);
    }
  }
  lay.hdr = upload(hdr.data(), hdr.size() * 4, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  lay.prim = upload(prim.data(), prim.size() * 4, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  return lay;
}

static Geometry buildGeometry(const char* name, UINT q128) {
  Geometry g{}; g.name = name; g.q128 = q128;
  g.l128 = buildLayout(128, q128, QUADS_X / q128);
  g.l64 = buildLayout(64, q128 / 2, 2 * (QUADS_X / q128));
  std::vector<uint32_t> ib; g.meshletPrimStart.resize(g.l128.meshlets + 1);
  for (UINT m = 0; m < g.l128.meshlets; m++) {
    g.meshletPrimStart[m] = (UINT)(ib.size() / 3);
    for (UINT i = 0; i < q128; i++) {
      UINT base = m * 128, a = 2 * i, b = 2 * i + 1, c = 2 * i + 2, d = 2 * i + 3;
      ib.insert(ib.end(), { base + a, base + b, base + c, base + b, base + d, base + c });
    }
  }
  g.meshletPrimStart[g.l128.meshlets] = (UINT)(ib.size() / 3);
  g.totalPrims = (UINT)(ib.size() / 3);
  g.ibPrebuilt = upload(ib.data(), ib.size() * 4, D3D12_RESOURCE_STATE_INDEX_BUFFER);
  return g;
}

static std::vector<Draw> makeDraws(UINT meshlets, bool tiny) {
  std::vector<Draw> d;
  if (!tiny) {
    UINT n = 8, per = (meshlets + n - 1) / n;
    for (UINT f = 0, i = 0; f < meshlets; f += per, i++) d.push_back({ f, std::min(per, meshlets - f), (int)(i & 1), 0, 0 });
    return d;
  }
  Rng r{ 0x9E3779B97F4A7C15ull }; UINT f = 0; int pso = 0; UINT left = r.range(1, 7);
  while (f < meshlets) {
    UINT c = std::min(r.range(1, 8), meshlets - f);
    d.push_back({ f, c, pso, 0, 0 }); f += c;
    if (--left == 0) { pso ^= 1; left = r.range(1, 7); }
  }
  return d;
}

static bool g_zTest = false;
static void zt(D3D12_DEPTH_STENCIL_DESC& d) { if (g_zTest) { d.DepthFunc = D3D12_COMPARISON_FUNC_EQUAL; d.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO; } }
static ID3D12PipelineState* makeMeshPso(const Blob* ms, const Blob* ps) {
  struct { CD3DX12_PIPELINE_STATE_STREAM_ROOT_SIGNATURE rs; CD3DX12_PIPELINE_STATE_STREAM_MS ms; CD3DX12_PIPELINE_STATE_STREAM_PS ps;
           CD3DX12_PIPELINE_STATE_STREAM_RENDER_TARGET_FORMATS rtf; CD3DX12_PIPELINE_STATE_STREAM_DEPTH_STENCIL_FORMAT dsf;
           CD3DX12_PIPELINE_STATE_STREAM_RASTERIZER rast; CD3DX12_PIPELINE_STATE_STREAM_DEPTH_STENCIL dss; } s;
  s.rs = rsGfx; s.ms = CD3DX12_SHADER_BYTECODE(ms->data, ms->size); s.ps = CD3DX12_SHADER_BYTECODE(ps->data, ps->size);
  D3D12_RT_FORMAT_ARRAY f{}; f.NumRenderTargets = 1; f.RTFormats[0] = DXGI_FORMAT_R32_UINT; s.rtf = f;
  s.dsf = DXGI_FORMAT_D32_FLOAT;
  CD3DX12_RASTERIZER_DESC rd(D3D12_DEFAULT); rd.CullMode = D3D12_CULL_MODE_NONE; s.rast = rd;
  CD3DX12_DEPTH_STENCIL_DESC dd(D3D12_DEFAULT); zt(dd); s.dss = dd;
  D3D12_PIPELINE_STATE_STREAM_DESC sd{ sizeof(s), &s };
  ID3D12PipelineState* p; CK(dev->CreatePipelineState(&sd, IID_PPV_ARGS(&p))); return p;
}
static ID3D12PipelineState* makeVsPso(const Blob* vs, const Blob* ps) {
  D3D12_GRAPHICS_PIPELINE_STATE_DESC d{}; d.pRootSignature = rsGfx;
  d.VS = { vs->data, vs->size }; d.PS = { ps->data, ps->size };
  d.BlendState = CD3DX12_BLEND_DESC(D3D12_DEFAULT); d.SampleMask = ~0u;
  d.RasterizerState = CD3DX12_RASTERIZER_DESC(D3D12_DEFAULT); d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  d.DepthStencilState = CD3DX12_DEPTH_STENCIL_DESC(D3D12_DEFAULT); zt(d.DepthStencilState);
  d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE; d.NumRenderTargets = 1; d.RTVFormats[0] = DXGI_FORMAT_R32_UINT;
  d.DSVFormat = DXGI_FORMAT_D32_FLOAT; d.SampleDesc.Count = 1;
  ID3D12PipelineState* p; CK(dev->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&p))); return p;
}
static ID3D12PipelineState* csPso;

enum Kind { MS, VS_SPLIT_NAIVE, VS_SPLIT_HOIST, VS_PREBUILT, VS_SPLIT_SINGLE };
struct Variant { std::string name; Kind kind; int L; ID3D12PipelineState* pso[2]; int hashGroup; };

static UINT32 fbits(float f) { UINT32 u; memcpy(&u, &f, 4); return u; }

static void setRoot(ID3D12GraphicsCommandList6* l, bool compute, UINT first) {
  UINT32 rc[8] = { first, fbits(1.0f), fbits(2.0f / QUADS_X), fbits(2.0f / GRID_ROWS), 0, 0, 0, 0 };
  if (compute) l->SetComputeRoot32BitConstants(0, 8, rc, 0); else l->SetGraphicsRoot32BitConstants(0, 8, rc, 0);
}

enum Mode { CLEAN, PERDRAW, STATS };
static const UINT MAX_TS = 65536;

static UINT record(ID3D12GraphicsCommandList6* l, const Variant& v, const Geometry& g, const std::vector<Draw>& draws, Mode mode, bool keepDepth = false) {
  const Layout& lay = (v.L == 64) ? g.l64 : g.l128;
  auto rtv = cpuStart(rtvHeap); auto dsv = cpuStart(dsvHeap);
  UINT clr[4] = { 0, 0, 0, 0 }; l->ClearRenderTargetView(rtv, (float*)clr, 0, nullptr);
  if (!keepDepth) l->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
  l->OMSetRenderTargets(1, &rtv, FALSE, &dsv);
  D3D12_VIEWPORT vp{ 0, 0, (float)W_RT, (float)H_RT, 0, 1 }; D3D12_RECT sc{ 0, 0, (LONG)W_RT, (LONG)H_RT };
  l->RSSetViewports(1, &vp); l->RSSetScissorRects(1, &sc);
  l->SetGraphicsRootSignature(rsGfx);
  l->SetGraphicsRootShaderResourceView(1, lay.hdr->GetGPUVirtualAddress());
  l->SetGraphicsRootShaderResourceView(2, lay.prim->GetGPUVirtualAddress());
  bool split = v.kind == VS_SPLIT_NAIVE || v.kind == VS_SPLIT_HOIST || v.kind == VS_SPLIT_SINGLE;
  if (split) {
    l->SetComputeRootSignature(rsCmp);
    l->SetComputeRootShaderResourceView(1, lay.hdr->GetGPUVirtualAddress());
    l->SetComputeRootShaderResourceView(2, lay.prim->GetGPUVirtualAddress());
    l->SetComputeRootUnorderedAccessView(3, ibSplit->GetGPUVirtualAddress());
  }
  if (v.kind != MS) {
    l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    D3D12_INDEX_BUFFER_VIEW ibv{};
    ID3D12Resource* ib = (v.kind == VS_PREBUILT) ? g.ibPrebuilt : ibSplit;
    ibv.BufferLocation = ib->GetGPUVirtualAddress(); ibv.SizeInBytes = (UINT)descOf(ib).Width; ibv.Format = DXGI_FORMAT_R32_UINT;
    l->IASetIndexBuffer(&ibv);
  }
  UINT ts = 0;
  if (mode == STATS) l->BeginQuery(statsHeap, stats1 ? D3D12_QUERY_TYPE_PIPELINE_STATISTICS1 : D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
  l->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, ts++);
  auto toUav = CD3DX12_RESOURCE_BARRIER::Transition(ibSplit, D3D12_RESOURCE_STATE_INDEX_BUFFER, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  auto toIb = CD3DX12_RESOURCE_BARRIER::Transition(ibSplit, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDEX_BUFFER);
  if (v.kind == VS_SPLIT_SINGLE) {
    UINT tot = 0; for (auto& d : draws) tot += d.count;
    l->ResourceBarrier(1, &toUav); l->SetPipelineState(csPso); setRoot(l, true, draws.front().first); l->Dispatch(tot, 1, 1);
    l->ResourceBarrier(1, &toIb);
  }
  if (v.kind == VS_SPLIT_HOIST) {
    l->ResourceBarrier(1, &toUav); l->SetPipelineState(csPso);
    for (auto& d : draws) { setRoot(l, true, d.first); l->Dispatch(d.count, 1, 1); }
    l->ResourceBarrier(1, &toIb);
  }
  int cur = -1;
  for (auto& d0 : draws) {
    UINT first = d0.first, count = d0.count;
    if (v.L == 64) { first *= 2; count *= 2; }
    if (v.kind == VS_SPLIT_NAIVE) {
      l->ResourceBarrier(1, &toUav); l->SetPipelineState(csPso); setRoot(l, true, first); l->Dispatch(count, 1, 1);
      l->ResourceBarrier(1, &toIb); cur = -1;
    }
    if (cur != d0.pso) { l->SetPipelineState(v.pso[d0.pso]); cur = d0.pso; }
    setRoot(l, false, first);
    if (v.kind == MS) l->DispatchMesh(count, 1, 1);
    else if (v.kind == VS_PREBUILT) {
      UINT s = g.meshletPrimStart[first], e = g.meshletPrimStart[first + count];
      l->DrawIndexedInstanced((e - s) * 3, 1, s * 3, 0, 0);
    } else l->DrawIndexedInstanced(count * 128 * 3, 1, first * 128 * 3, 0, 0);
    if (mode == PERDRAW && ts < MAX_TS - 1) l->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, ts++);
  }
  l->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, ts++);
  if (mode == STATS) {
    l->EndQuery(statsHeap, stats1 ? D3D12_QUERY_TYPE_PIPELINE_STATISTICS1 : D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
    l->ResolveQueryData(statsHeap, stats1 ? D3D12_QUERY_TYPE_PIPELINE_STATISTICS1 : D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0, 1, rbQuery, MAX_TS * 8);
  }
  l->ResolveQueryData(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 0, ts, rbQuery, 0);
  return ts;
}

static uint64_t fnv(const uint8_t* p, size_t n, uint64_t h) { for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 0x100000001b3ull; } return h; }

static UINT64 g_cov, g_dcov;
static void hashTargets(uint64_t& hr, uint64_t& hd) {
  CK(alloc->Reset()); auto l = newList();
  D3D12_RESOURCE_BARRIER b[2] = { CD3DX12_RESOURCE_BARRIER::Transition(rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
                                  CD3DX12_RESOURCE_BARRIER::Transition(ds, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_SOURCE) };
  l->ResourceBarrier(2, b);
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{}; UINT64 tot;
  auto rd = descOf(rt); dev->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, &tot);
  CD3DX12_TEXTURE_COPY_LOCATION d1(rbRt, fp), s1(rt, 0); l->CopyTextureRegion(&d1, 0, 0, 0, &s1, nullptr);
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT fpd{}; auto dd = descOf(ds); dev->GetCopyableFootprints(&dd, 0, 1, 0, &fpd, nullptr, nullptr, &tot);
  CD3DX12_TEXTURE_COPY_LOCATION d2(rbDs, fpd), s2(ds, 0); l->CopyTextureRegion(&d2, 0, 0, 0, &s2, nullptr);
  for (auto& x : b) std::swap(x.Transition.StateBefore, x.Transition.StateAfter);
  l->ResourceBarrier(2, b); CK(l->Close()); runList(l); l->Release();
  uint8_t* p; CK(rbRt->Map(0, nullptr, (void**)&p)); hr = 0xcbf29ce484222325ull;
  g_cov = 0; for (UINT y = 0; y < H_RT; y++) { const uint32_t* row = (const uint32_t*)(p + fp.Offset + (size_t)y * fp.Footprint.RowPitch); hr = fnv((const uint8_t*)row, W_RT * 4, hr); for (UINT x = 0; x < W_RT; x++) g_cov += row[x] != 0; }
  rbRt->Unmap(0, nullptr);
  CK(rbDs->Map(0, nullptr, (void**)&p)); hd = 0xcbf29ce484222325ull;
  g_dcov = 0; for (UINT y = 0; y < H_RT; y++) { const float* row = (const float*)(p + fpd.Offset + (size_t)y * fpd.Footprint.RowPitch); hd = fnv((const uint8_t*)row, W_RT * 4, hd); for (UINT x = 0; x < W_RT; x++) g_dcov += row[x] < 1.0f; }
  rbDs->Unmap(0, nullptr);
}

static void zfight(const Geometry& g, FILE* zf) {
  const char* modes[] = { "madheavy", "gisheavy", "madlight", "gislight" }; const int ks[] = { 16, 60 };
  const char* kinds[] = { "ms128", "ms64", "vs" };
  auto draws = makeDraws(g.l128.meshlets, false);
  for (int K : ks) for (const char* m : modes) {
    Variant w[3], t[3];
    char pn[64]; snprintf(pn, sizeof pn, "zf_psmark_k%d", K); const Blob* ps = findBlob(pn);
    for (int k = 0; k < 3; k++) {
      char nm[64]; snprintf(nm, sizeof nm, "zf_%s_%s_k%d", kinds[k], m, K); const Blob* b = findBlob(nm);
      if (!b || !ps) { fprintf(stderr, "missing %s\n", nm); exit(2); }
      bool mesh = k < 2; Kind kd = mesh ? MS : VS_PREBUILT; int L = k == 1 ? 64 : 128;
      g_zTest = false; ID3D12PipelineState* pw = mesh ? makeMeshPso(b, ps) : makeVsPso(b, ps);
      g_zTest = true; ID3D12PipelineState* pt = mesh ? makeMeshPso(b, ps) : makeVsPso(b, ps); g_zTest = false;
      w[k] = { kinds[k], kd, L, { pw, pw }, 0 }; t[k] = { kinds[k], kd, L, { pt, pt }, 0 };
    }
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) {
      CK(alloc->Reset()); auto l = newList();
      record(l, w[a], g, draws, CLEAN); record(l, t[b], g, draws, CLEAN, true);
      CK(l->Close()); runList(l); l->Release();
      uint64_t hr, hd; hashTargets(hr, hd);
      long long fails = (long long)g_dcov - (long long)g_cov;
      fprintf(zf, "%d,%s,%s,%s,%llu,%llu,%lld,%016llx\n", K, m, kinds[a], kinds[b], (unsigned long long)g_dcov, (unsigned long long)g_cov, fails, (unsigned long long)hd);
      printf("  zfight K=%2d %-9s depth by %-5s then EQUAL by %-5s: covered %llu passed %llu FAIL %lld  depth %016llx\n", K, m, kinds[a], kinds[b],
             (unsigned long long)g_dcov, (unsigned long long)g_cov, fails, (unsigned long long)hd);
    }
    fflush(zf); fflush(stdout);
    for (int k = 0; k < 3; k++) { w[k].pso[0]->Release(); t[k].pso[0]->Release(); }
  }
}

static double median(std::vector<double> v);
static void bindprobe(const Geometry& g, int reps, int warm) {
  ID3D12RootSignature* rsBp;
  { CD3DX12_ROOT_PARAMETER p[4]; p[0].InitAsConstants(8, 0); p[1].InitAsShaderResourceView(0); p[2].InitAsShaderResourceView(1); p[3].InitAsShaderResourceView(2);
    ID3DBlob *sb, *eb; CD3DX12_ROOT_SIGNATURE_DESC d(4, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED);
    eb = nullptr; if (FAILED(D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &sb, &eb))) { fprintf(stderr, "rs serialize failed: %s\n", eb ? (char*)eb->GetBufferPointer() : "?"); exit(2); }
    CK(dev->CreateRootSignature(0, sb->GetBufferPointer(), sb->GetBufferSize(), IID_PPV_ARGS(&rsBp))); }
  const UINT HANDLE = 37;
  ID3D12DescriptorHeap* heap; { D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 64, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE }; CK(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap))); }
  { D3D12_SHADER_RESOURCE_VIEW_DESC sd{}; sd.Format = DXGI_FORMAT_UNKNOWN; sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER; sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sd.Buffer.NumElements = g.l128.meshlets; sd.Buffer.StructureByteStride = 16;
    D3D12_CPU_DESCRIPTOR_HANDLE h = cpuStart(heap); h.ptr += (SIZE_T)HANDLE * dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    dev->CreateShaderResourceView(g.l128.hdr, &sd, h); }
  std::vector<uint32_t> tab(64, 0); tab[3] = (10u << 4) | 5u; tab[10] = HANDLE; tab[4] = HANDLE;
  ID3D12Resource* tabBuf = upload(tab.data(), tab.size() * 4, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  const char* modes[4] = { "none", "rootconst", "table1", "chain2" }; const UINT slot[4] = { 0, HANDLE, 4, 3 };
  ID3D12PipelineState* pso[4]; ID3D12RootSignature* keep = rsGfx; rsGfx = rsBp;
  for (int m = 0; m < 4; m++) { char nm[64]; snprintf(nm, sizeof nm, "bp_ms_%s", modes[m]); const Blob* b = findBlob(nm); if (!b) { fprintf(stderr, "missing %s\n", nm); exit(2); } pso[m] = makeMeshPso(b, findBlob("ps_f32_k16_A")); }
  rsGfx = keep;
  const UINT ND = 4900; const UINT sizes[3] = { 1, 4, 16 };
  FILE* f = fopen("bindprobe.csv", "w"); fprintf(f, "groups_per_draw,draws,mode,median_ms,min_ms,max_ms,ns_per_draw_vs_none,rt_hash,covered_px\n");
  printf("bind probe: MS K=16 light, %u draws/pass, pass timestamps only, median of %d\n", ND, reps);
  for (UINT n : sizes) {
    ID3D12CommandAllocator* al[4]; ID3D12GraphicsCommandList6* ls[4];
    for (int m = 0; m < 4; m++) {
      CK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al[m])));
      CK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al[m], nullptr, IID_PPV_ARGS(&ls[m])));
      auto l = ls[m]; auto rtv = cpuStart(rtvHeap); auto dsv = cpuStart(dsvHeap);
      UINT clr[4] = { 0, 0, 0, 0 }; l->ClearRenderTargetView(rtv, (float*)clr, 0, nullptr); l->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
      l->OMSetRenderTargets(1, &rtv, FALSE, &dsv);
      D3D12_VIEWPORT vp{ 0, 0, (float)W_RT, (float)H_RT, 0, 1 }; D3D12_RECT sc{ 0, 0, (LONG)W_RT, (LONG)H_RT }; l->RSSetViewports(1, &vp); l->RSSetScissorRects(1, &sc);
      l->SetDescriptorHeaps(1, &heap); l->SetGraphicsRootSignature(rsBp);
      l->SetGraphicsRootShaderResourceView(1, g.l128.hdr->GetGPUVirtualAddress()); l->SetGraphicsRootShaderResourceView(2, g.l128.prim->GetGPUVirtualAddress());
      l->SetGraphicsRootShaderResourceView(3, tabBuf->GetGPUVirtualAddress()); l->SetPipelineState(pso[m]);
      l->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
      for (UINT i = 0; i < ND; i++) {
        UINT first = (i * n) % (g.l128.meshlets - n);
        UINT32 rc[8] = { first, fbits(1.0f), fbits(2.0f / QUADS_X), fbits(2.0f / GRID_ROWS), slot[m], 0, 0, 0 };
        l->SetGraphicsRoot32BitConstants(0, 8, rc, 0); l->DispatchMesh(n, 1, 1);
      }
      l->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 1); l->ResolveQueryData(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, rbQuery, 0);
      CK(l->Close());
    }
    std::vector<double> t[4];
    for (int r = 0; r < warm + reps; r++) for (int m = 0; m < 4; m++) {
      runList(ls[m]); UINT64* p; CK(rbQuery->Map(0, nullptr, (void**)&p)); double ms = (p[1] - p[0]) * 1000.0 / tsFreq; rbQuery->Unmap(0, nullptr);
      if (r >= warm) t[m].push_back(ms);
    }
    double base = median(t[0]);
    for (int m = 0; m < 4; m++) {
      runList(ls[m]); uint64_t hr, hd; hashTargets(hr, hd);
      double md = median(t[m]), mn = *std::min_element(t[m].begin(), t[m].end()), mx = *std::max_element(t[m].begin(), t[m].end());
      fprintf(f, "%u,%u,%s,%.4f,%.4f,%.4f,%.1f,%016llx,%llu\n", n, ND, modes[m], md, mn, mx, (md - base) * 1e6 / ND, (unsigned long long)hr, (unsigned long long)g_cov);
      printf("  %2u groups/draw %-9s %7.3f ms (min %.3f max %.3f)  %+7.1f ns/draw vs none  rt %016llx cov %llu\n", n, modes[m], md, mn, mx, (md - base) * 1e6 / ND, (unsigned long long)hr, (unsigned long long)g_cov);
    }
    double c2 = median(t[3]), rcm = median(t[1]);
    printf("  => %2u groups/draw: (chain2 - rootconst) = %.3f ms per %u draws = %.1f ns/draw; x6688 draws = %.3f ms/frame\n", n, c2 - rcm, ND, (c2 - rcm) * 1e6 / ND, (c2 - rcm) / ND * 6688);
    fflush(f); fflush(stdout);
    waitIdle(); for (int m = 0; m < 4; m++) { ls[m]->Release(); al[m]->Release(); }
  }
  fclose(f);
}

static bool larpRunning() {
  HANDLE s = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0); PROCESSENTRY32W e{ sizeof(e) }; bool found = false;
  if (Process32FirstW(s, &e)) do { if (_wcsicmp(e.szExeFile, L"larp.exe") == 0) found = true; } while (Process32NextW(s, &e));
  CloseHandle(s); return found;
}

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size() / 2]; }

int main(int argc, char** argv) {
  int reps = 11, warm = 2, pdReps = 3; bool quick = false, debug = false, zonly = false, bponly = false;
  for (int i = 1; i < argc; i++) { if (!strcmp(argv[i], "--quick")) quick = true; if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
    if (!strcmp(argv[i], "--debug")) debug = true;
    if (!strcmp(argv[i], "--zfight")) zonly = true;
    if (!strcmp(argv[i], "--bindprobe")) bponly = true;
    if (!strcmp(argv[i], "--small")) { W_RT = 480; H_RT = 270; GRID_ROWS = 20; QUADS_X = 228; }
    if (!strcmp(argv[i], "--k") && i + 1 < argc) onlyK = atoi(argv[++i]);
    if (!strcmp(argv[i], "--w") && i + 1 < argc) onlyW = argv[++i]; }
  if (quick) { reps = 3; warm = 1; pdReps = 1; }
  if (larpRunning()) { fprintf(stderr, "larp.exe is running; refusing to touch the GPU\n"); return 3; }
  auto t0 = std::chrono::steady_clock::now();

  if (debug) { ID3D12Debug* d; if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&d)))) { d->EnableDebugLayer(); printf("debug layer on\n"); } else printf("debug layer unavailable\n"); }
  IDXGIFactory6* fac; CK(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)));
  IDXGIAdapter1* ad = nullptr;
  for (UINT i = 0; fac->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)) != DXGI_ERROR_NOT_FOUND; i++) {
    DXGI_ADAPTER_DESC1 d; ad->GetDesc1(&d); if (!(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) break; ad->Release(); ad = nullptr;
  }
  if (!ad) { fprintf(stderr, "no hardware adapter\n"); return 2; }
  DXGI_ADAPTER_DESC1 ades; ad->GetDesc1(&ades);
  LARGE_INTEGER umd{}; ad->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd);
  printf("adapter: %ls vendor %04x device %04x umd %u.%u.%u.%u\n", ades.Description, ades.VendorId, ades.DeviceId,
         HIWORD(umd.HighPart), LOWORD(umd.HighPart), HIWORD(umd.LowPart), LOWORD(umd.LowPart));
  if (FAILED(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&dev)))) CK(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)));
  D3D12_FEATURE_DATA_D3D12_OPTIONS7 o7{}; dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, &o7, sizeof(o7));
  D3D12_FEATURE_DATA_D3D12_OPTIONS9 o9{}; dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, &o9, sizeof(o9));
  D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4{}; dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof(o4));
  stats1 = o9.MeshShaderPipelineStatsSupported; g_native16 = o4.Native16BitShaderOpsSupported;
  printf("mesh tier %d, ms pipeline stats %d, native16 %d\n", o7.MeshShaderTier, o9.MeshShaderPipelineStatsSupported, o4.Native16BitShaderOpsSupported);
  if (o7.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED) { fprintf(stderr, "no mesh shaders\n"); return 2; }

  D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT; CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)));
  CK(queue->GetTimestampFrequency(&tsFreq));
  CK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))); fenceEv = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  CK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)));

  {
    CD3DX12_ROOT_PARAMETER p[4]; p[0].InitAsConstants(8, 0); p[1].InitAsShaderResourceView(0); p[2].InitAsShaderResourceView(1); p[3].InitAsUnorderedAccessView(0);
    ID3DBlob *sb, *eb;
    CD3DX12_ROOT_SIGNATURE_DESC g(3, p); CK(D3D12SerializeRootSignature(&g, D3D_ROOT_SIGNATURE_VERSION_1, &sb, &eb));
    CK(dev->CreateRootSignature(0, sb->GetBufferPointer(), sb->GetBufferSize(), IID_PPV_ARGS(&rsGfx)));
    CD3DX12_ROOT_SIGNATURE_DESC c(4, p); CK(D3D12SerializeRootSignature(&c, D3D_ROOT_SIGNATURE_VERSION_1, &sb, &eb));
    CK(dev->CreateRootSignature(0, sb->GetBufferPointer(), sb->GetBufferSize(), IID_PPV_ARGS(&rsCmp)));
  }
  {
    D3D12_COMPUTE_PIPELINE_STATE_DESC cd{}; cd.pRootSignature = rsCmp; auto b = findBlob("cs_index"); cd.CS = { b->data, b->size };
    CK(dev->CreateComputePipelineState(&cd, IID_PPV_ARGS(&csPso)));
  }
  {
    CD3DX12_HEAP_PROPERTIES hp(D3D12_HEAP_TYPE_DEFAULT);
    auto rd = CD3DX12_RESOURCE_DESC::Tex2D(DXGI_FORMAT_R32_UINT, W_RT, H_RT, 1, 1); rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_CLEAR_VALUE cv{}; cv.Format = DXGI_FORMAT_R32_UINT;
    CK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_RENDER_TARGET, &cv, IID_PPV_ARGS(&rt)));
    auto dd = CD3DX12_RESOURCE_DESC::Tex2D(DXGI_FORMAT_D32_FLOAT, W_RT, H_RT, 1, 1); dd.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    D3D12_CLEAR_VALUE dc{}; dc.Format = DXGI_FORMAT_D32_FLOAT; dc.DepthStencil.Depth = 1.0f;
    CK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &dd, D3D12_RESOURCE_STATE_DEPTH_WRITE, &dc, IID_PPV_ARGS(&ds)));
    D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1 }; CK(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtvHeap)));
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV; CK(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&dsvHeap)));
    dev->CreateRenderTargetView(rt, nullptr, cpuStart(rtvHeap));
    dev->CreateDepthStencilView(ds, nullptr, cpuStart(dsvHeap));
    UINT64 tot; D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp; dev->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, &tot);
    rbRt = makeBuf(tot, D3D12_HEAP_TYPE_READBACK); dev->GetCopyableFootprints(&dd, 0, 1, 0, &fp, nullptr, nullptr, &tot); rbDs = makeBuf(tot, D3D12_HEAP_TYPE_READBACK);
    rbQuery = makeBuf(MAX_TS * 8 + 4096, D3D12_HEAP_TYPE_READBACK);
    D3D12_QUERY_HEAP_DESC qh{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, MAX_TS }; CK(dev->CreateQueryHeap(&qh, IID_PPV_ARGS(&tsHeap)));
    qh.Type = stats1 ? D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1 : D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS; qh.Count = 1;
    CK(dev->CreateQueryHeap(&qh, IID_PPV_ARGS(&statsHeap)));
  }

  Geometry geos[2] = { buildGeometry("full", 62), buildGeometry("60pct", 38) };
  UINT maxMeshlets = std::max(geos[0].l128.meshlets, geos[1].l128.meshlets);
  ibSplit = makeBuf((UINT64)maxMeshlets * 128 * 12, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  { CK(alloc->Reset()); auto l = newList(); auto b = CD3DX12_RESOURCE_BARRIER::Transition(ibSplit, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_INDEX_BUFFER);
    l->ResourceBarrier(1, &b); CK(l->Close()); runList(l); l->Release(); }
  for (auto& g : geos) printf("geometry %s: %u meshlets(128) %u meshlets(64) %u tris, %u verts/meshlet\n", g.name, g.l128.meshlets, g.l64.meshlets, g.totalPrims, 2 * (g.q128 + 1));

  if (bponly) { bindprobe(geos[0], reps, warm); printf("done in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); return 0; }
  { FILE* zf = fopen("zfight.csv", "w"); fprintf(zf, "K,alu,depth_writer,equal_tester,covered_px,passed_px,fail_px,depth_hash\n");
    printf("z-fight test (geometry full, 8 draws, PS writes 1 on EQUAL pass):\n"); zfight(geos[0], zf); fclose(zf); }
  if (zonly) { printf("done in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); return 0; }
  FILE* csv = fopen("msbench.csv", "w");
  fprintf(csv, "K,W,fill,draws,ndraws,variant,status,median_ms,min_ms,max_ms,perdraw_pass_ms,perdraw_sum_ms,inflation,vs_inv,ms_inv,ps_inv,c_prims,ia_prims,cs_inv,rt_hash,ds_hash,hash_group,match_ref,rt_covered_px,depth_covered_px\n");

  const int KS[] = { 16, 32, 60, 68 }; const char* WN[] = { "light", "heavy" };
  for (int K : KS) for (const char* W : WN) {
    if ((onlyK && K != onlyK) || (!onlyW.empty() && onlyW != W)) continue;
    int K2 = K / 2;
    auto pso = [&](bool mesh, const std::string& a, const std::string& b, const std::string& pa, const std::string& pb, Variant& v) -> bool {
      const Blob *x = findBlob(a), *y = findBlob(b), *p = findBlob(pa), *q = findBlob(pb);
      if (!x || !y || !p || !q) return false;
      v.pso[0] = mesh ? makeMeshPso(x, p) : makeVsPso(x, p); v.pso[1] = mesh ? makeMeshPso(y, q) : makeVsPso(y, q); return true;
    };
    auto nm = [&](const char* s, int k, const char* tw) { char buf[128]; snprintf(buf, sizeof buf, "%s_k%d_%s_%s", s, k, W, tw); return std::string(buf); };
    auto pn = [&](const char* s, int k, const char* tw) { char buf[128]; snprintf(buf, sizeof buf, "%s_k%d_%s", s, k, tw); return std::string(buf); };
    auto tc = std::chrono::steady_clock::now();
    std::vector<Variant> vars; std::vector<std::string> illegal;
    auto add = [&](const char* name, Kind kind, int L, bool mesh, const char* sh, int k, const char* ps, int hg) {
      Variant v{ name, kind, L, { nullptr, nullptr }, hg };
      if (pso(mesh, nm(sh, k, "A"), nm(sh, k, "B"), pn(ps, k, "A"), pn(ps, k, "B"), v)) vars.push_back(v); else illegal.push_back(name);
    };
    add("ms128", MS, 128, true, "ms128_f32", K, "ps_f32", 0);
    add("ms128_fp16", MS, 128, true, "ms128_f16", K, "ps_f16", 2);
    add("ms128_trimK2", MS, 128, true, "ms128_f32", K2, "ps_f32", 1);
    add("ms64", MS, 64, true, "ms64_f32", K, "ps_f32", 0);
    add("vs_split_naive", VS_SPLIT_NAIVE, 128, false, "vs_f32", K, "ps_f32", 0);
    { std::vector<Variant> extra; for (auto& v : vars) if (v.name == "vs_split_naive") { Variant h = v; h.name = "vs_split_hoist"; h.kind = VS_SPLIT_HOIST; extra.push_back(h); h.name = "vs_split_single"; h.kind = VS_SPLIT_SINGLE; extra.push_back(h); }
      for (auto& e : extra) vars.push_back(e); }
    add("vs_prebuilt", VS_PREBUILT, 128, false, "vs_f32", K, "ps_f32", 0);
    add("vs_prebuilt_trimK2", VS_PREBUILT, 128, false, "vs_f32", K2, "ps_f32", 1);
    double psoMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
    printf("K=%d W=%s: %zu variants, PSO create %.0f ms\n", K, W, vars.size(), psoMs); fflush(stdout);

    for (auto& g : geos) for (int tiny = 0; tiny < 2; tiny++) {
      auto draws = makeDraws(g.l128.meshlets, tiny);
      size_t nv = vars.size();
      std::vector<ID3D12GraphicsCommandList6*> clean(nv), pd(nv), st(nv);
      std::vector<ID3D12CommandAllocator*> al(nv);
      std::vector<UINT> pdCount(nv);
      for (size_t i = 0; i < nv; i++) {
        CK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al[i])));
        for (int m = 0; m < 3; m++) {
          ID3D12GraphicsCommandList6* l; CK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al[i], nullptr, IID_PPV_ARGS(&l)));
          UINT n = record(l, vars[i], g, draws, (Mode)m); CK(l->Close());
          (m == 0 ? clean : m == 1 ? pd : st)[i] = l; if (m == 1) pdCount[i] = n;
        }
      }
      std::vector<std::vector<double>> times(nv), pdPass(nv), pdSum(nv);
      auto readTs = [&](UINT n) { std::vector<UINT64> t(n); UINT64* p; D3D12_RANGE r{ 0, n * 8 }; CK(rbQuery->Map(0, &r, (void**)&p)); memcpy(t.data(), p, n * 8); rbQuery->Unmap(0, nullptr); return t; };
      for (int rep = 0; rep < warm + reps; rep++) for (size_t i = 0; i < nv; i++) {
        runList(clean[i]); auto t = readTs(2);
        if (rep >= warm) times[i].push_back((t[1] - t[0]) * 1000.0 / tsFreq);
      }
      for (int rep = 0; rep < pdReps; rep++) for (size_t i = 0; i < nv; i++) {
        runList(pd[i]); auto t = readTs(pdCount[i]);
        pdPass[i].push_back((t.back() - t[0]) * 1000.0 / tsFreq);
        double s = 0; for (size_t j = 1; j + 1 < t.size(); j++) s += (t[j] - t[j - 1]) * 1000.0 / tsFreq; pdSum[i].push_back(s);
      }
      std::vector<uint64_t> HR(nv), HD(nv), CV(nv), DC(nv); std::vector<std::vector<UINT64>> ST(nv, std::vector<UINT64>(14));
      for (size_t i = 0; i < nv; i++) {
        runList(st[i]);
        { UINT64* p; CK(rbQuery->Map(0, nullptr, (void**)&p)); memcpy(ST[i].data(), p + MAX_TS, sizeof(UINT64) * (stats1 ? 14 : 11)); rbQuery->Unmap(0, nullptr); }
        runList(clean[i]); hashTargets(HR[i], HD[i]); CV[i] = g_cov; DC[i] = g_dcov;
      }
      auto refIdx = [&](int grp) -> int { const char* rn = grp == 0 ? "vs_prebuilt" : grp == 1 ? "vs_prebuilt_trimK2" : nullptr;
        if (!rn) return -1; for (size_t j = 0; j < nv; j++) if (vars[j].name == rn) return (int)j; return -1; };
      for (size_t i = 0; i < nv; i++) {
        UINT64* s = ST[i].data(); uint64_t hr = HR[i], hd = HD[i]; g_cov = CV[i]; g_dcov = DC[i];
        int r = refIdx(vars[i].hashGroup); const char* match = r < 0 ? "n/a" : (int)i == r ? "ref" :
          (HR[r] == hr && HD[r] == hd) ? "MATCH" : (HD[r] == hd ? "RT_DIFF" : (HR[r] == hr ? "DS_DIFF" : "DIFF"));
        // stats layout: IAVertices IAPrimitives VSInvocations GSInvocations GSPrimitives CInvocations CPrimitives PSInvocations HSInvocations DSInvocations CSInvocations [ASInvocations MSInvocations MSPrimitives]
        auto& tv = times[i];
        double med = median(tv), mn = *std::min_element(tv.begin(), tv.end()), mx = *std::max_element(tv.begin(), tv.end());
        double pdp = median(pdPass[i]), pds = median(pdSum[i]);
        fprintf(csv, "%d,%s,%s,%s,%zu,%s,ok,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%llu,%llu,%llu,%llu,%llu,%llu,%016llx,%016llx,%d,%s,%llu,%llu\n",
                K, W, g.name, tiny ? "tiny" : "huge", draws.size(), vars[i].name.c_str(), med, mn, mx, pdp, pds, pdp / med,
                (unsigned long long)s[2], (unsigned long long)(stats1 ? s[12] : 0), (unsigned long long)s[7], (unsigned long long)s[6], (unsigned long long)s[1], (unsigned long long)s[10],
                (unsigned long long)hr, (unsigned long long)hd, vars[i].hashGroup, match, (unsigned long long)g_cov, (unsigned long long)g_dcov);
        printf("  K=%2d %-5s %-5s %-4s %-20s %8.3f ms (min %.3f)  perdraw-ts pass %8.3f ms  x%.2f  %s cov %llu/%llu\n", K, W, g.name, tiny ? "tiny" : "huge",
               vars[i].name.c_str(), med, mn, pdp, pdp / med, match, (unsigned long long)g_cov, (unsigned long long)g_dcov);
      }
      for (auto& n : illegal) fprintf(csv, "%d,%s,%s,%s,%zu,%s,illegal_d3d12_32KiB,,,,,,,,,,,,,,,,\n", K, W, g.name, tiny ? "tiny" : "huge", draws.size(), n.c_str());
      fflush(csv); fflush(stdout);
      waitIdle();
      for (size_t i = 0; i < nv; i++) { clean[i]->Release(); pd[i]->Release(); st[i]->Release(); al[i]->Release(); }
    }
    for (auto& v : vars) if (v.kind != VS_SPLIT_HOIST && v.kind != VS_SPLIT_SINGLE) { v.pso[0]->Release(); v.pso[1]->Release(); }
  }
  fclose(csv);
  printf("done in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return 0;
}
