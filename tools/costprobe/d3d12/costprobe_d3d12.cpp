// costprobe_d3d12: compile synthetic DXIL compute kernels through the D3D12
// driver, record compile time and ID3D12PipelineState::GetCachedBlob size
// (and the blob itself), and optionally run them: "exact" kernels read an
// input file and write their output words back to a file, "time" kernels are
// dispatched repeatedly between timestamp queries.
//
// No window, no swap chain. Usage:
//   costprobe_d3d12.exe MANIFEST.tsv OUTDIR [--adapter nvidia|warp|N]
// MANIFEST lines (tab separated, '#' comments):
//   compile NAME DXIL
//   exact   NAME DXIL INPUT.bin THREADS OUTWORDS_PER_THREAD
//   time    NAME DXIL GROUPS ITERS REPS
// Kernels use: RootConstants(num32BitConstants=4, b0), UAV(u0, space=1)
// (input), UAV(u1, space=1) (output), with the root signature embedded.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#define CHECK(x)                                                                                   \
	do                                                                                             \
	{                                                                                              \
		HRESULT hr_ = (x);                                                                         \
		if (FAILED(hr_))                                                                           \
		{                                                                                          \
			fprintf(stderr, "%s failed: 0x%08lx (line %d)\n", #x, (unsigned long)hr_, __LINE__);   \
			return false;                                                                          \
		}                                                                                          \
	} while (0)

template <class T> struct Com
{
	T *p = nullptr;
	Com() = default;
	Com(const Com &) = delete;
	Com &operator=(const Com &) = delete;
	~Com() { reset(); }
	void reset()
	{
		if (p)
			p->Release();
		p = nullptr;
	}
	T **put()
	{
		reset();
		return &p;
	}
	T *operator->() const { return p; }
	operator T *() const { return p; }
};

static std::vector<uint8_t> read_file(const std::string &path)
{
	std::ifstream f(path, std::ios::binary);
	return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static bool write_file(const std::string &path, const void *data, size_t n)
{
	FILE *f = fopen(path.c_str(), "wb");
	if (!f)
		return false;
	fwrite(data, 1, n, f);
	fclose(f);
	return true;
}

struct Gpu
{
	Com<IDXGIFactory6> factory;
	Com<IDXGIAdapter1> adapter;
	Com<ID3D12Device> device;
	Com<ID3D12CommandQueue> queue;
	Com<ID3D12CommandAllocator> alloc;
	Com<ID3D12GraphicsCommandList> list;
	Com<ID3D12Fence> fence;
	HANDLE event = nullptr;
	uint64_t fence_value = 0;
	uint64_t ts_freq = 0;
	std::string desc;

	bool init(const std::string &want)
	{
		CHECK(CreateDXGIFactory2(0, __uuidof(IDXGIFactory6), (void **)factory.put()));
		if (want == "warp")
		{
			CHECK(factory->EnumWarpAdapter(__uuidof(IDXGIAdapter1), (void **)adapter.put()));
		}
		else
		{
			int pick = -1;
			for (UINT i = 0;; i++)
			{
				Com<IDXGIAdapter1> a;
				if (factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
				                                        __uuidof(IDXGIAdapter1), (void **)a.put()) != S_OK)
					break;
				DXGI_ADAPTER_DESC1 d;
				a->GetDesc1(&d);
				char name[256];
				WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, name, sizeof name, nullptr, nullptr);
				fprintf(stderr, "adapter %u: %s vendor 0x%04x\n", i, name, d.VendorId);
				bool ok = (want == "nvidia") ? d.VendorId == 0x10DE : (want == std::to_string(i));
				if (want.empty() && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE))
					ok = true;
				if (ok && pick < 0)
				{
					pick = int(i);
					adapter.p = a.p;
					a.p = nullptr;
				}
			}
			if (pick < 0)
			{
				fprintf(stderr, "no adapter matches '%s'\n", want.c_str());
				return false;
			}
		}
		DXGI_ADAPTER_DESC1 d;
		adapter->GetDesc1(&d);
		char name[256];
		WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, name, sizeof name, nullptr, nullptr);
		LARGE_INTEGER umd{};
		adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd);
		char buf[512];
		snprintf(buf, sizeof buf, "%s (vendor 0x%04x device 0x%04x, UMD %u.%u.%u.%u)", name, d.VendorId, d.DeviceId,
		         HIWORD(umd.HighPart), LOWORD(umd.HighPart), HIWORD(umd.LowPart), LOWORD(umd.LowPart));
		desc = buf;
		if (FAILED(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device), (void **)device.put())))
			CHECK(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), (void **)device.put()));
		D3D12_FEATURE_DATA_SHADER_MODEL sm{ (D3D_SHADER_MODEL)0x66 };
		if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm)) ||
		    sm.HighestShaderModel < (D3D_SHADER_MODEL)0x66)
			fprintf(stderr, "warning: device reports shader model below 6.6\n");
		D3D12_COMMAND_QUEUE_DESC qd{};
		qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
		CHECK(device->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), (void **)queue.put()));
		CHECK(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, __uuidof(ID3D12CommandAllocator),
		                                     (void **)alloc.put()));
		CHECK(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr,
		                                __uuidof(ID3D12GraphicsCommandList), (void **)list.put()));
		CHECK(list->Close());
		CHECK(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence), (void **)fence.put()));
		event = CreateEventA(nullptr, FALSE, FALSE, nullptr);
		CHECK(queue->GetTimestampFrequency(&ts_freq));
		return true;
	}

	bool begin()
	{
		CHECK(alloc->Reset());
		CHECK(list->Reset(alloc, nullptr));
		return true;
	}

	bool submit_wait()
	{
		CHECK(list->Close());
		ID3D12CommandList *l = list;
		queue->ExecuteCommandLists(1, &l);
		fence_value++;
		CHECK(queue->Signal(fence, fence_value));
		if (fence->GetCompletedValue() < fence_value)
		{
			CHECK(fence->SetEventOnCompletion(fence_value, event));
			if (WaitForSingleObject(event, 60000) != WAIT_OBJECT_0)
			{
				fprintf(stderr, "GPU wait timed out\n");
				return false;
			}
		}
		HRESULT r = device->GetDeviceRemovedReason();
		if (FAILED(r))
		{
			fprintf(stderr, "device removed: 0x%08lx\n", (unsigned long)r);
			return false;
		}
		return true;
	}

	bool buffer(uint64_t size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state, ID3D12Resource **out)
	{
		D3D12_HEAP_PROPERTIES hp{};
		hp.Type = heap;
		D3D12_RESOURCE_DESC rd{};
		rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		rd.Width = std::max<uint64_t>(size, 256);
		rd.Height = 1;
		rd.DepthOrArraySize = 1;
		rd.MipLevels = 1;
		rd.SampleDesc.Count = 1;
		rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		rd.Flags = heap == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
		CHECK(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr,
		                                      __uuidof(ID3D12Resource), (void **)out));
		return true;
	}
};

struct Kernel
{
	Com<ID3D12RootSignature> rs;
	Com<ID3D12PipelineState> pso;
	double compile_ms = 0;
	size_t blob_bytes = 0;
};

static bool make_kernel(Gpu &g, const std::vector<uint8_t> &dxil, Kernel &k, const std::string &blob_path)
{
	CHECK(g.device->CreateRootSignature(0, dxil.data(), dxil.size(), __uuidof(ID3D12RootSignature),
	                                    (void **)k.rs.put()));
	D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
	pd.pRootSignature = k.rs;
	pd.CS.pShaderBytecode = dxil.data();
	pd.CS.BytecodeLength = dxil.size();
	auto t0 = std::chrono::steady_clock::now();
	CHECK(g.device->CreateComputePipelineState(&pd, __uuidof(ID3D12PipelineState), (void **)k.pso.put()));
	auto t1 = std::chrono::steady_clock::now();
	k.compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
	Com<ID3DBlob> blob;
	if (SUCCEEDED(k.pso->GetCachedBlob(blob.put())) && blob.p)
	{
		k.blob_bytes = blob->GetBufferSize();
		if (!blob_path.empty())
			write_file(blob_path, blob->GetBufferPointer(), blob->GetBufferSize());
	}
	return true;
}

static void uav_barrier(Gpu &g)
{
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
	g.list->ResourceBarrier(1, &b);
}

static void transition(Gpu &g, ID3D12Resource *r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
{
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = r;
	b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
	b.Transition.StateBefore = from;
	b.Transition.StateAfter = to;
	g.list->ResourceBarrier(1, &b);
}

// Upload `input` into a fresh default buffer `src`, make an output buffer
// `dst` of `out_bytes`.
static bool io_buffers(Gpu &g, const std::vector<uint8_t> &input, uint64_t out_bytes, Com<ID3D12Resource> &src,
                       Com<ID3D12Resource> &dst, Com<ID3D12Resource> &up)
{
	uint64_t in_bytes = std::max<uint64_t>(input.size(), 256);
	if (!g.buffer(in_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, src.put()))
		return false;
	if (!g.buffer(out_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, dst.put()))
		return false;
	if (!g.buffer(in_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, up.put()))
		return false;
	void *p = nullptr;
	CHECK(up->Map(0, nullptr, &p));
	memset(p, 0, in_bytes);
	if (!input.empty())
		memcpy(p, input.data(), input.size());
	up->Unmap(0, nullptr);
	if (!g.begin())
		return false;
	g.list->CopyBufferRegion(src, 0, up, 0, in_bytes);
	transition(g, src, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	return g.submit_wait();
}

static void bind(Gpu &g, Kernel &k, ID3D12Resource *src, ID3D12Resource *dst, uint32_t iters, uint32_t n)
{
	g.list->SetComputeRootSignature(k.rs);
	g.list->SetPipelineState(k.pso);
	uint32_t c[4] = { iters, n, 0, 0 };
	g.list->SetComputeRoot32BitConstants(0, 4, c, 0);
	g.list->SetComputeRootUnorderedAccessView(1, src->GetGPUVirtualAddress());
	g.list->SetComputeRootUnorderedAccessView(2, dst->GetGPUVirtualAddress());
}

static bool run_exact(Gpu &g, Kernel &k, const std::string &input_path, uint32_t threads, uint32_t words,
                      const std::string &out_path)
{
	auto input = read_file(input_path);
	if (input.empty())
	{
		fprintf(stderr, "empty input %s\n", input_path.c_str());
		return false;
	}
	uint64_t out_bytes = uint64_t(threads) * words * 4;
	Com<ID3D12Resource> src, dst, up, rb;
	if (!io_buffers(g, input, out_bytes, src, dst, up))
		return false;
	if (!g.buffer(out_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, rb.put()))
		return false;
	if (!g.begin())
		return false;
	bind(g, k, src, dst, 1, threads);
	g.list->Dispatch((threads + 63) / 64, 1, 1);
	transition(g, dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
	g.list->CopyBufferRegion(rb, 0, dst, 0, out_bytes);
	if (!g.submit_wait())
		return false;
	void *p = nullptr;
	D3D12_RANGE r{ 0, (SIZE_T)out_bytes };
	CHECK(rb->Map(0, &r, &p));
	bool ok = write_file(out_path, p, out_bytes);
	rb->Unmap(0, nullptr);
	return ok;
}

static bool run_time(Gpu &g, Kernel &k, uint32_t groups, uint32_t iters, uint32_t reps, std::vector<double> &ns)
{
	std::vector<uint8_t> input(64 * 1024);
	for (size_t i = 0; i < input.size(); i++)
		input[i] = uint8_t(i * 131 + 7);
	Com<ID3D12Resource> src, dst, up, rb;
	if (!io_buffers(g, input, uint64_t(groups) * 64 * 4 * 2, src, dst, up))
		return false;
	D3D12_QUERY_HEAP_DESC qd{};
	qd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
	qd.Count = 2 * (reps + 2);
	Com<ID3D12QueryHeap> qh;
	CHECK(g.device->CreateQueryHeap(&qd, __uuidof(ID3D12QueryHeap), (void **)qh.put()));
	if (!g.buffer(qd.Count * 8, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, rb.put()))
		return false;
	if (!g.begin())
		return false;
	bind(g, k, src, dst, iters, groups * 64);
	for (uint32_t r = 0; r < reps + 2; r++)
	{
		g.list->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 2 * r);
		g.list->Dispatch(groups, 1, 1);
		g.list->EndQuery(qh, D3D12_QUERY_TYPE_TIMESTAMP, 2 * r + 1);
		uav_barrier(g);
	}
	g.list->ResolveQueryData(qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, qd.Count, rb, 0);
	if (!g.submit_wait())
		return false;
	uint64_t *t = nullptr;
	D3D12_RANGE rr{ 0, (SIZE_T)qd.Count * 8 };
	CHECK(rb->Map(0, &rr, (void **)&t));
	for (uint32_t r = 2; r < reps + 2; r++) // the first two are warm-up
		ns.push_back(double(t[2 * r + 1] - t[2 * r]) * 1e9 / double(g.ts_freq));
	rb->Unmap(0, nullptr);
	return true;
}

static std::vector<std::string> split(const std::string &s)
{
	std::vector<std::string> v;
	std::string cur;
	for (char c : s)
	{
		if (c == '\t')
		{
			v.push_back(cur);
			cur.clear();
		}
		else if (c != '\r')
			cur += c;
	}
	v.push_back(cur);
	return v;
}

int main(int argc, char **argv)
{
	if (argc < 3)
	{
		fprintf(stderr, "usage: costprobe_d3d12 MANIFEST.tsv OUTDIR [--adapter nvidia|warp|N]\n");
		return 2;
	}
	std::string manifest = argv[1], out = argv[2], want = "nvidia";
	for (int i = 3; i + 1 < argc; i++)
		if (!strcmp(argv[i], "--adapter"))
			want = argv[i + 1];
	CreateDirectoryA(out.c_str(), nullptr);
	CreateDirectoryA((out + "/blobs").c_str(), nullptr);
	CreateDirectoryA((out + "/exact").c_str(), nullptr);
	Gpu g;
	if (!g.init(want))
		return 1;
	fprintf(stderr, "device: %s, timestamp %llu Hz\n", g.desc.c_str(), (unsigned long long)g.ts_freq);
	FILE *res = fopen((out + "/d3d12.tsv").c_str(), "w");
	fprintf(res, "# device\t%s\n", g.desc.c_str());
	fprintf(res, "name\tmode\tcompile_ms\tblob_bytes\tstatus\tns_median\tns_min\tns_all\n");
	std::ifstream mf(manifest);
	std::string line;
	int n = 0, failed = 0;
	auto base = manifest.substr(0, manifest.find_last_of("/\\") + 1);
	auto rel = [&](const std::string &p) { return (p.size() > 1 && (p[0] == '/' || p[1] == ':')) ? p : base + p; };
	while (std::getline(mf, line))
	{
		if (line.empty() || line[0] == '#')
			continue;
		auto f = split(line);
		if (f.size() < 3)
			continue;
		const std::string &mode = f[0], &name = f[1];
		auto dxil = read_file(rel(f[2]));
		Kernel k;
		n++;
		std::string status = "ok";
		std::vector<double> ns;
		if (dxil.empty())
			status = "missing-dxil";
		else if (!make_kernel(g, dxil, k, out + "/blobs/" + name + ".blob"))
			status = "compile-failed";
		else if (mode == "exact" && f.size() >= 6)
		{
			if (!run_exact(g, k, rel(f[3]), uint32_t(std::stoul(f[4])), uint32_t(std::stoul(f[5])),
			               out + "/exact/" + name + ".out"))
				status = "run-failed";
		}
		else if (mode == "time" && f.size() >= 6)
		{
			if (!run_time(g, k, uint32_t(std::stoul(f[3])), uint32_t(std::stoul(f[4])), uint32_t(std::stoul(f[5])),
			              ns))
				status = "run-failed";
		}
		if (status != "ok")
			failed++;
		std::vector<double> sorted = ns;
		std::sort(sorted.begin(), sorted.end());
		std::ostringstream all;
		for (size_t i = 0; i < ns.size(); i++)
			all << (i ? "," : "") << (long long)ns[i];
		fprintf(res, "%s\t%s\t%.2f\t%zu\t%s\t%.0f\t%.0f\t%s\n", name.c_str(), mode.c_str(), k.compile_ms,
		        k.blob_bytes, status.c_str(), sorted.empty() ? 0.0 : sorted[sorted.size() / 2],
		        sorted.empty() ? 0.0 : sorted[0], all.str().c_str());
		fflush(res);
		fprintf(stderr, "[%d] %s %s: %s %.1f ms blob %zu\n", n, mode.c_str(), name.c_str(), status.c_str(),
		        k.compile_ms, k.blob_bytes);
		if (status == "run-failed" && FAILED(g.device->GetDeviceRemovedReason()))
		{
			fprintf(stderr, "device lost; stopping\n");
			break;
		}
	}
	fclose(res);
	fprintf(stderr, "done: %d kernels, %d failed\n", n, failed);
	return failed ? 3 : 0;
}
