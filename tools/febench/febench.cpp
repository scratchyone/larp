// febench: offscreen D3D12 microbench of the per-draw cost of a title-like stream of tiny draws and
// dispatches (SCR-1659): CPU recording time (driver + API calls, measured around the recording) and
// GPU time of the pass (timestamps around the whole pass only), for the direct stream versus the same
// stream converted to ExecuteIndirect runs (one call per run of equal pipeline/root signature/table,
// root constants + root CBV + group count from an argument buffer), with output hashes to show the
// conversion draws the same pixels. Synthetic shaders and geometry; no window, no files read.
// Writes febench.csv in the working directory. Refuses to run while larp.exe is running.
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
#include <algorithm>

#include "shaders.inc"

#define CK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { fprintf(stderr, "FAIL 0x%08lx at %s:%d: %s\n", (unsigned long)hr_, __FILE__, __LINE__, #x); dieReason(); exit(2); } } while (0)

static ID3D12Device2* dev;
static void dieReason() {
  if (dev) { HRESULT r = dev->GetDeviceRemovedReason(); if (r != S_OK) fprintf(stderr, "device removed reason 0x%08lx\n", (unsigned long)r); }
}

static const UINT W = 1920, H = 1080;
static const int P = 16;          // programs
static const int R = 16;          // root signature layouts
static const int MATS = 64;       // table descriptors
static UINT N = 8000;             // commands per pass

struct Rng { uint64_t s; uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 11); } uint32_t range(uint32_t lo, uint32_t hi) { return lo + next() % (hi - lo + 1); } };

struct Cmd { int pso; int mat; UINT groups; bool runStart; };

static ID3D12CommandQueue* queue;
static ID3D12Fence* fence; static UINT64 fenceVal; static HANDLE fenceEv;
static ID3D12CommandAllocator* alloc;
static ID3D12GraphicsCommandList* list; static ID3D12GraphicsCommandList6* list6;
static UINT64 tsFreq;
static ID3D12QueryHeap* tsHeap;
static ID3D12Resource *tsRb;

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
static void begin() { CK(alloc->Reset()); CK(list->Reset(alloc, nullptr)); }
static void submit() { CK(list->Close()); ID3D12CommandList* ls[] = { list }; queue->ExecuteCommandLists(1, ls); waitIdle(); }
static double qpcMs(LARGE_INTEGER a, LARGE_INTEGER b) { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return double(b.QuadPart - a.QuadPart) * 1000.0 / double(f.QuadPart); }
static D3D12_CPU_DESCRIPTOR_HANDLE cpuStart(ID3D12DescriptorHeap* h) { D3D12_CPU_DESCRIPTOR_HANDLE r; h->GetCPUDescriptorHandleForHeapStart(&r); return r; }
static D3D12_GPU_DESCRIPTOR_HANDLE gpuStart(ID3D12DescriptorHeap* h) { D3D12_GPU_DESCRIPTOR_HANDLE r; h->GetGPUDescriptorHandleForHeapStart(&r); return r; }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size() / 2]; }
static uint64_t fnv(const uint8_t* p, size_t n, uint64_t h = 1469598103934665603ull) { for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; } return h; }

static bool larpRunning() {
  HANDLE s = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0); PROCESSENTRY32W e{ sizeof(e) }; bool found = false;
  if (Process32FirstW(s, &e)) do { if (_wcsicmp(e.szExeFile, L"larp.exe") == 0) found = true; } while (Process32NextW(s, &e));
  CloseHandle(s); return found;
}

// Root signature layout r: r one-dword dummy constant params first (registers b10..), then the real ones,
// so the parameter indices differ between layouts. Graphics: b0 16 constants, b1 root CBV, t0 table.
// Compute: b0 16 constants, u0 root UAV.
struct RS { ID3D12RootSignature* rs; UINT b0, b1, t0; ID3D12CommandSignature* sig; };
static RS makeRS(int r, bool compute) {
  std::vector<D3D12_ROOT_PARAMETER1> ps;
  for (int i = 0; i < r; i++) { D3D12_ROOT_PARAMETER1 p{}; p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; p.Constants = { (UINT)(10 + i), 0, 1 }; p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL; ps.push_back(p); }
  RS out{}; out.b0 = (UINT)ps.size();
  { D3D12_ROOT_PARAMETER1 p{}; p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; p.Constants = { 0, 0, 16 }; p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL; ps.push_back(p); }
  static D3D12_DESCRIPTOR_RANGE1 range{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE, 0 };
  if (!compute) {
    out.b1 = (UINT)ps.size();
    { D3D12_ROOT_PARAMETER1 p{}; p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; p.Descriptor = { 1, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE }; p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL; ps.push_back(p); }
    out.t0 = (UINT)ps.size();
    { D3D12_ROOT_PARAMETER1 p{}; p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; p.DescriptorTable = { 1, &range }; p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL; ps.push_back(p); }
  } else {
    out.b1 = (UINT)ps.size();
    { D3D12_ROOT_PARAMETER1 p{}; p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p.Descriptor = { 0, 0, D3D12_ROOT_DESCRIPTOR_FLAG_NONE }; p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL; ps.push_back(p); }
  }
  D3D12_VERSIONED_ROOT_SIGNATURE_DESC d{}; d.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
  d.Desc_1_1.NumParameters = (UINT)ps.size(); d.Desc_1_1.pParameters = ps.data();
  ID3DBlob *blob, *err = nullptr;
  if (FAILED(D3D12SerializeVersionedRootSignature(&d, &blob, &err))) { fprintf(stderr, "rs: %s\n", err ? (const char*)err->GetBufferPointer() : "?"); exit(2); }
  CK(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&out.rs)));
  D3D12_INDIRECT_ARGUMENT_DESC a[3] = {};
  a[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT; a[0].Constant = { out.b0, 0, 16 };
  UINT n = 1, stride = 64;
  if (!compute) { a[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW; a[1].ConstantBufferView = { out.b1 }; n = 2; stride += 8; }
  a[n].Type = compute ? D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH : D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH; n++; stride += 12;
  D3D12_COMMAND_SIGNATURE_DESC sd{ stride, n, a, 0 };
  CK(dev->CreateCommandSignature(&sd, out.rs, IID_PPV_ARGS(&out.sig)));
  return out;
}

struct Csv { FILE* f; } csv;

int main(int argc, char** argv) {
  int reps = 15, warm = 3; bool debug = false;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--debug")) debug = true;
    if (!strcmp(argv[i], "--quick")) { reps = 3; warm = 1; }
    if (!strcmp(argv[i], "--n") && i + 1 < argc) N = (UINT)atoi(argv[++i]);
  }
  if (larpRunning()) { fprintf(stderr, "larp.exe is running; refusing to touch the GPU\n"); return 3; }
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
  CK(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)));
  D3D12_FEATURE_DATA_D3D12_OPTIONS7 o7{};
  bool mesh = SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, &o7, sizeof(o7))) && o7.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED;
  if (!mesh) printf("no mesh shaders: mesh variants skipped (smoke test only)\n");

  D3D12_COMMAND_QUEUE_DESC qd{ D3D12_COMMAND_LIST_TYPE_DIRECT };
  CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)));
  CK(queue->GetTimestampFrequency(&tsFreq));
  CK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))); fenceEv = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  CK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)));
  CK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, IID_PPV_ARGS(&list))); CK(list->Close()); if (mesh) CK(list->QueryInterface(IID_PPV_ARGS(&list6)));
  D3D12_QUERY_HEAP_DESC qh{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0 }; CK(dev->CreateQueryHeap(&qh, IID_PPV_ARGS(&tsHeap)));
  tsRb = makeBuf(16, D3D12_HEAP_TYPE_READBACK);

  // Render target (R32_UINT), its readback.
  ID3D12Resource* rt;
  { CD3DX12_HEAP_PROPERTIES hp(D3D12_HEAP_TYPE_DEFAULT); auto d = CD3DX12_RESOURCE_DESC::Tex2D(DXGI_FORMAT_R32_UINT, W, H, 1, 1, 1, 0, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    D3D12_CLEAR_VALUE cv{ DXGI_FORMAT_R32_UINT, {0, 0, 0, 0} };
    CK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_RENDER_TARGET, &cv, IID_PPV_ARGS(&rt))); }
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp; UINT64 rtBytes;
  { D3D12_RESOURCE_DESC d; rt->GetDesc(&d); dev->GetCopyableFootprints(&d, 0, 1, 0, &fp, nullptr, nullptr, &rtBytes); }
  ID3D12Resource* rtRb = makeBuf(rtBytes, D3D12_HEAP_TYPE_READBACK);
  ID3D12DescriptorHeap* rtvHeap; { D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1 }; CK(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtvHeap))); }
  D3D12_CPU_DESCRIPTOR_HANDLE rtv = cpuStart(rtvHeap);
  dev->CreateRenderTargetView(rt, nullptr, rtv);

  // Materials: one buffer of MATS uints, MATS one-element SRVs in a shader-visible heap.
  ID3D12Resource* matBuf = makeBuf(MATS * 4, D3D12_HEAP_TYPE_UPLOAD);
  { uint32_t* p; CK(matBuf->Map(0, nullptr, (void**)&p)); for (int i = 0; i < MATS; i++) p[i] = i * 7 + 1; matBuf->Unmap(0, nullptr); }
  ID3D12DescriptorHeap* heap; { D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, MATS, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE }; CK(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap))); }
  UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  for (int i = 0; i < MATS; i++) {
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{}; sv.Format = DXGI_FORMAT_R32_UINT; sv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER; sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.Buffer.FirstElement = i; sv.Buffer.NumElements = 1;
    D3D12_CPU_DESCRIPTOR_HANDLE h = cpuStart(heap); h.ptr += (SIZE_T)i * inc;
    dev->CreateShaderResourceView(matBuf, &sv, h);
  }
  D3D12_GPU_DESCRIPTOR_HANDLE heapGpu = gpuStart(heap);

  // Per-command CBVs (256 B each) and the argument buffer, persistently mapped.
  const UINT maxN = std::max<UINT>(N, 1);
  ID3D12Resource* cbBuf = makeBuf((UINT64)maxN * 256, D3D12_HEAP_TYPE_UPLOAD);
  { uint8_t* p; CK(cbBuf->Map(0, nullptr, (void**)&p)); for (UINT i = 0; i < maxN; i++) { uint32_t v[4] = { i * 13u + 5u, 0, 0, 0 }; memcpy(p + (size_t)i * 256, v, 16); } cbBuf->Unmap(0, nullptr); }
  D3D12_GPU_VIRTUAL_ADDRESS cbGpu = cbBuf->GetGPUVirtualAddress();
  ID3D12Resource* argBuf = makeBuf((UINT64)maxN * 84, D3D12_HEAP_TYPE_UPLOAD);
  uint8_t* argMap; CK(argBuf->Map(0, nullptr, (void**)&argMap));

  // Compute output.
  const UINT64 outBytes = (1ull << 21) * 4;
  ID3D12Resource* outBuf = makeBuf(outBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
  begin(); { auto b = CD3DX12_RESOURCE_BARRIER::Transition(outBuf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS); list->ResourceBarrier(1, &b); } submit();
  ID3D12Resource* zeros = makeBuf(outBytes, D3D12_HEAP_TYPE_UPLOAD);
  { void* p; CK(zeros->Map(0, nullptr, &p)); memset(p, 0, outBytes); zeros->Unmap(0, nullptr); }
  ID3D12Resource* outRb = makeBuf(outBytes, D3D12_HEAP_TYPE_READBACK);

  // Root signatures and pipelines.
  RS gRS[R], cRS[R];
  for (int r = 0; r < R; r++) { gRS[r] = makeRS(r, false); cRS[r] = makeRS(r, true); }
  // gPso[rsMode][p]: rsMode 0 = every program on layout 0; 1 = program p on layout p.
  ID3D12PipelineState *gPso[2][P], *cPso[2][P];
  for (int m = 0; m < 2; m++) for (int p = 0; p < P; p++) {
    int r = m ? p % R : 0;
    D3DX12_MESH_SHADER_PIPELINE_STATE_DESC d{};
    d.pRootSignature = gRS[r].rs;
    d.MS = { g_ms[p].data, g_ms[p].size }; d.PS = { g_ps.data, g_ps.size };
    d.BlendState = CD3DX12_BLEND_DESC(D3D12_DEFAULT); d.SampleMask = UINT_MAX;
    d.RasterizerState = CD3DX12_RASTERIZER_DESC(D3D12_DEFAULT); d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    d.DepthStencilState = CD3DX12_DEPTH_STENCIL_DESC(D3D12_DEFAULT); d.DepthStencilState.DepthEnable = FALSE;
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE; d.NumRenderTargets = 1; d.RTVFormats[0] = DXGI_FORMAT_R32_UINT;
    d.DSVFormat = DXGI_FORMAT_UNKNOWN; d.SampleDesc = { 1, 0 };
    gPso[m][p] = nullptr;
    if (mesh) {
      auto s = CD3DX12_PIPELINE_MESH_STATE_STREAM(d);
      D3D12_PIPELINE_STATE_STREAM_DESC sd{ sizeof(s), &s };
      CK(dev->CreatePipelineState(&sd, IID_PPV_ARGS(&gPso[m][p])));
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC cd{}; cd.pRootSignature = cRS[r].rs; cd.CS = { g_cs[p].data, g_cs[p].size };
    CK(dev->CreateComputePipelineState(&cd, IID_PPV_ARGS(&cPso[m][p])));
  }

  // The title-like stream: runs of 1-7 commands on one program, a new program (and material) per run.
  auto makeStream = [&](uint32_t maxGroups, uint64_t seed) {
    std::vector<Cmd> s; Rng rng{ seed }; int last = -1;
    while (s.size() < N) {
      int p; do { p = (int)rng.range(0, P - 1); } while (p == last); last = p;
      int mat = (int)rng.range(0, MATS - 1); UINT len = rng.range(1, 7);
      for (UINT i = 0; i < len && s.size() < N; i++) s.push_back({ p, mat, rng.range(1, maxGroups), i == 0 });
    }
    return s;
  };
  std::vector<Cmd> gs = makeStream(8, 0x9e3779b97f4a7c15ull), cs = makeStream(4, 0x2545f4914f6cdd1dull);
  UINT gRuns = 0, cRuns = 0, gGroups = 0, cGroups = 0;
  for (auto& c : gs) { gRuns += c.runStart; gGroups += c.groups; }
  for (auto& c : cs) { cRuns += c.runStart; cGroups += c.groups; }
  printf("stream: %u mesh draws in %u runs (%u groups), %u dispatches in %u runs (%u groups)\n", N, gRuns, gGroups, N, cRuns, cGroups);

  auto constants = [](UINT i, const Cmd& c, uint32_t out[16]) {
    memset(out, 0, 64); out[0] = i; out[1] = (uint32_t)c.pso; out[2] = c.groups; out[15] = i * 2654435761u;
  };
  D3D12_VIEWPORT vp{ 0, 0, (float)W, (float)H, 0, 1 }; D3D12_RECT sc{ 0, 0, (LONG)W, (LONG)H };

  // Variants. Each records the whole pass between two timestamps.
  struct Variant { const char* name; bool compute; int rsMode; int mode; bool barrier; };
  // mode: 0 direct, 1 EI per run, 2 EI per command (count 1), 3 one merged command (GPU lower bound, other output)
  std::vector<Variant> vs = {
    { "mesh_direct_rs1", false, 0, 0, false }, { "mesh_ei_runs_rs1", false, 0, 1, false }, { "mesh_ei_each_rs1", false, 0, 2, false },
    { "mesh_direct_rsP", false, 1, 0, false }, { "mesh_ei_runs_rsP", false, 1, 1, false },
    { "mesh_merged", false, 0, 3, false },
    { "cs_direct_rs1", true, 0, 0, false }, { "cs_ei_runs_rs1", true, 0, 1, false }, { "cs_direct_rsP", true, 1, 0, false }, { "cs_ei_runs_rsP", true, 1, 1, false },
    { "cs_merged", true, 0, 3, false },
    { "cs_direct_rs1_uavbarrier", true, 0, 0, true },
  };

  auto record = [&](const Variant& v) {
    auto& st = v.compute ? cs : gs;
    RS* rss = v.compute ? cRS : gRS;
    auto& psos = v.compute ? cPso[v.rsMode] : gPso[v.rsMode];
    ID3D12DescriptorHeap* hs[] = { heap };
    list->SetDescriptorHeaps(1, hs);
    if (!v.compute) { list->OMSetRenderTargets(1, &rtv, FALSE, nullptr); list->RSSetViewports(1, &vp); list->RSSetScissorRects(1, &sc); }
    if (v.mode == 3) {
      UINT total = v.compute ? cGroups : gGroups; uint32_t k[16]; constants(0, st[0], k);
      if (v.compute) { list->SetComputeRootSignature(rss[0].rs); list->SetPipelineState(psos[0]); list->SetComputeRoot32BitConstants(rss[0].b0, 16, k, 0); list->SetComputeRootUnorderedAccessView(rss[0].b1, outBuf->GetGPUVirtualAddress()); list->Dispatch(total, 1, 1); }
      else { list->SetGraphicsRootSignature(rss[0].rs); list->SetPipelineState(psos[0]); list->SetGraphicsRoot32BitConstants(rss[0].b0, 16, k, 0); list->SetGraphicsRootConstantBufferView(rss[0].b1, cbGpu); D3D12_GPU_DESCRIPTOR_HANDLE t = heapGpu; list->SetGraphicsRootDescriptorTable(rss[0].t0, t); list6->DispatchMesh(total, 1, 1); }
      return;
    }
    int curRs = -1, curPso = -1; UINT runFirst = 0;
    UINT stride = v.compute ? 76 : 84;
    for (UINT i = 0; i < N; i++) {
      const Cmd& c = st[i];
      int r = v.rsMode ? c.pso % R : 0;
      RS& rs = rss[r];
      bool newRs = r != curRs;
      if (newRs) { if (v.compute) list->SetComputeRootSignature(rs.rs); else list->SetGraphicsRootSignature(rs.rs); curRs = r; }
      if (c.pso != curPso) { list->SetPipelineState(psos[c.pso]); curPso = c.pso; }
      if (c.runStart || newRs) {
        runFirst = i;
        if (v.compute) list->SetComputeRootUnorderedAccessView(rs.b1, outBuf->GetGPUVirtualAddress());
        else { D3D12_GPU_DESCRIPTOR_HANDLE t = heapGpu; t.ptr += (UINT64)c.mat * inc; list->SetGraphicsRootDescriptorTable(rs.t0, t); }
      }
      uint32_t k[16]; constants(i, c, k);
      if (v.mode == 0) {
        if (v.compute) { list->SetComputeRoot32BitConstants(rs.b0, 16, k, 0); list->Dispatch(c.groups, 1, 1); }
        else { list->SetGraphicsRoot32BitConstants(rs.b0, 16, k, 0); list->SetGraphicsRootConstantBufferView(rs.b1, cbGpu + (UINT64)i * 256); list6->DispatchMesh(c.groups, 1, 1); }
        if (v.barrier) { auto b = CD3DX12_RESOURCE_BARRIER::UAV(nullptr); list->ResourceBarrier(1, &b); }
        continue;
      }
      uint8_t* rec = argMap + (size_t)i * stride;
      memcpy(rec, k, 64);
      if (v.compute) { uint32_t g[3] = { c.groups, 1, 1 }; memcpy(rec + 64, g, 12); }
      else { UINT64 a = cbGpu + (UINT64)i * 256; memcpy(rec + 64, &a, 8); uint32_t g[3] = { c.groups, 1, 1 }; memcpy(rec + 72, g, 12); }
      if (v.mode == 2) { list->ExecuteIndirect(rs.sig, 1, argBuf, (UINT64)i * stride, nullptr, 0); continue; }
      // mode 1: the run ends at the next run start or root signature change.
      bool last = i + 1 == N || st[i + 1].runStart || (v.rsMode && st[i + 1].pso % R != r);
      if (last) {
        UINT first = runFirst;
        list->ExecuteIndirect(rs.sig, i - first + 1, argBuf, (UINT64)first * stride, nullptr, 0);
        // State leakage: constants and the CBV the signature set are undefined after it; every next
        // command sets its own, the table and UAV are not in the signature and stay.
      }
    }
  };

  csv.f = fopen("febench.csv", "w");
  fprintf(csv.f, "variant,commands,api_calls_note,cpu_record_ms_median,cpu_record_ns_per_command,gpu_ms_median,gpu_ns_per_command,output_hash,matches_direct\n");
  uint64_t gRef = 0, cRef = 0;
  for (auto& v : vs) {
    if (!v.compute && !mesh) continue;
    // Output pass: cleared target, one recording, the hash.
    begin();
    if (v.compute) {
      auto b0 = CD3DX12_RESOURCE_BARRIER::Transition(outBuf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST); list->ResourceBarrier(1, &b0);
      list->CopyBufferRegion(outBuf, 0, zeros, 0, outBytes);
      auto b1 = CD3DX12_RESOURCE_BARRIER::Transition(outBuf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS); list->ResourceBarrier(1, &b1);
    } else { const UINT clr[4] = { 0, 0, 0, 0 }; list->ClearRenderTargetView(rtv, (const float*)clr, 0, nullptr); }
    record(v);
    if (v.compute) {
      auto b0 = CD3DX12_RESOURCE_BARRIER::Transition(outBuf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE); list->ResourceBarrier(1, &b0);
      list->CopyBufferRegion(outRb, 0, outBuf, 0, outBytes);
      auto b1 = CD3DX12_RESOURCE_BARRIER::Transition(outBuf, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS); list->ResourceBarrier(1, &b1);
    } else {
      auto b0 = CD3DX12_RESOURCE_BARRIER::Transition(rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE); list->ResourceBarrier(1, &b0);
      D3D12_TEXTURE_COPY_LOCATION dst{ rtRb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }; dst.PlacedFootprint = fp;
      D3D12_TEXTURE_COPY_LOCATION src{ rt, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }; src.SubresourceIndex = 0;
      list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
      auto b1 = CD3DX12_RESOURCE_BARRIER::Transition(rt, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET); list->ResourceBarrier(1, &b1);
    }
    submit();
    uint64_t h; size_t nz = 0;
    if (v.compute) { uint8_t* p; CK(outRb->Map(0, nullptr, (void**)&p)); h = fnv(p, outBytes); for (UINT64 i = 0; i < outBytes / 4; i++) nz += ((uint32_t*)p)[i] != 0; outRb->Unmap(0, nullptr); }
    else { uint8_t* p; CK(rtRb->Map(0, nullptr, (void**)&p)); h = 1469598103934665603ull; for (UINT y = 0; y < H; y++) { h = fnv(p + (size_t)y * fp.Footprint.RowPitch, W * 4, h); for (UINT x = 0; x < W; x++) nz += ((uint32_t*)(p + (size_t)y * fp.Footprint.RowPitch))[x] != 0; } rtRb->Unmap(0, nullptr); }
    // The program index differs between layouts only through the pipeline, so rs1 and rsP draw the same.
    uint64_t& ref = v.compute ? cRef : gRef;
    if (!ref && v.mode == 0 && !v.barrier) ref = h;
    const char* match = v.mode == 3 ? "n/a" : (h == ref ? "yes" : "NO");

    std::vector<double> cpu, gpu;
    for (int rep = 0; rep < warm + reps; rep++) {
      begin();
      list->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
      LARGE_INTEGER t0, t1; QueryPerformanceCounter(&t0);
      record(v);
      QueryPerformanceCounter(&t1);
      list->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
      list->ResolveQueryData(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, tsRb, 0);
      submit();
      uint64_t* ts; CK(tsRb->Map(0, nullptr, (void**)&ts)); double g = double(ts[1] - ts[0]) * 1000.0 / double(tsFreq); tsRb->Unmap(0, nullptr);
      if (rep >= warm) { cpu.push_back(qpcMs(t0, t1)); gpu.push_back(g); }
    }
    double c = median(cpu), g = median(gpu);
    printf("%-26s cpu %7.3f ms (%6.1f ns/cmd)  gpu %7.3f ms (%6.1f ns/cmd)  hash %016llx covered %zu  same output as direct: %s\n",
           v.name, c, c * 1e6 / N, g, g * 1e6 / N, (unsigned long long)h, nz, match);
    fprintf(csv.f, "%s,%u,%s,%.4f,%.1f,%.4f,%.1f,%016llx,%s\n", v.name, N, v.compute ? (v.mode == 1 ? "runs" : "per-cmd") : (v.mode == 1 ? "runs" : "per-cmd"),
            c, c * 1e6 / N, g, g * 1e6 / N, (unsigned long long)h, match);
    fflush(stdout);
  }
  fclose(csv.f);
  printf("done\n");
  return 0;
}
