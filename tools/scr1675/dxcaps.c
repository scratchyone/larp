#define COBJMACROS
#define INITGUID
#include <windows.h>
#include <stdio.h>
#include <dxgi1_6.h>
#include <d3d11.h>
typedef struct { LUID AdapterLuid; UINT hAdapter; } OPENLUID;
typedef struct { UINT hAdapter; UINT Type; void* p; UINT sz; } QAI;
typedef LONG (APIENTRY *PFNOPEN)(OPENLUID*);
typedef LONG (APIENTRY *PFNQAI)(QAI*);
int main(void){
  HMODULE g=LoadLibraryA("gdi32.dll");
  PFNOPEN Open=(PFNOPEN)GetProcAddress(g,"D3DKMTOpenAdapterFromLuid");
  PFNQAI Q=(PFNQAI)GetProcAddress(g,"D3DKMTQueryAdapterInfo");
  IDXGIFactory6* f; if(FAILED(CreateDXGIFactory2(0,&IID_IDXGIFactory6,(void**)&f))){puts("factory fail");return 1;}
  BOOL tear=0; IDXGIFactory5_CheckFeatureSupport((IDXGIFactory5*)f,DXGI_FEATURE_PRESENT_ALLOW_TEARING,&tear,sizeof tear);
  printf("AllowTearing=%d\n",tear);
  IDXGIAdapter1* a;
  for(UINT i=0;IDXGIFactory1_EnumAdapters1((IDXGIFactory1*)f,i,&a)==S_OK;i++){
    DXGI_ADAPTER_DESC1 d; IDXGIAdapter1_GetDesc1(a,&d);
    printf("\nAdapter %u: %ls VRAM=%llu MiB\n",i,d.Description,(unsigned long long)d.DedicatedVideoMemory>>20);
    OPENLUID o={d.AdapterLuid,0}; LONG r=Open(&o);
    if(!r){ UINT caps=0; QAI q={o.hAdapter,70,&caps,4}; r=Q(&q);
      printf("  WDDM2.7 caps rc=%ld raw=0x%x HwSchSupported=%u HwSchEnabled=%u HwSchEnabledByDefault=%u IndepVidPnVSync=%u\n",r,caps,caps&1,(caps>>1)&1,(caps>>2)&1,(caps>>3)&1);}
    ID3D11Device* dev=0; D3D11CreateDevice((IDXGIAdapter*)a,D3D_DRIVER_TYPE_UNKNOWN,0,0,0,0,D3D11_SDK_VERSION,&dev,0,0);
    IDXGIOutput* out;
    for(UINT j=0;IDXGIAdapter1_EnumOutputs(a,j,&out)==S_OK;j++){
      IDXGIOutput6* o6=0; IDXGIOutput_QueryInterface(out,&IID_IDXGIOutput6,(void**)&o6);
      if(!o6){puts("  no Output6");continue;}
      DXGI_OUTPUT_DESC1 od; IDXGIOutput6_GetDesc1(o6,&od);
      printf("  Output %u: %ls %ldx%ld bpc=%u colorspace=%d maxLum=%.0f minLum=%.4f maxFullFrame=%.0f\n",j,od.DeviceName,
        od.DesktopCoordinates.right-od.DesktopCoordinates.left,od.DesktopCoordinates.bottom-od.DesktopCoordinates.top,od.BitsPerColor,od.ColorSpace,od.MaxLuminance,od.MinLuminance,od.MaxFullFrameLuminance);
      printf("    SupportsOverlays(MPO)=%d\n",IDXGIOutput2_SupportsOverlays((IDXGIOutput2*)o6));
      UINT hw=0; HRESULT hr=IDXGIOutput6_CheckHardwareCompositionSupport(o6,&hw);
      printf("    HWComposition hr=0x%lx flags=0x%x (1=fullscreen,2=windowed,4=cursor-stretched)\n",hr,hw);
      if(dev){ DXGI_FORMAT fm[]={DXGI_FORMAT_R10G10B10A2_UNORM,DXGI_FORMAT_R16G16B16A16_FLOAT,DXGI_FORMAT_B8G8R8A8_UNORM,DXGI_FORMAT_R8G8B8A8_UNORM};
        const char* fn[]={"R10G10B10A2","R16G16B16A16F","B8G8R8A8","R8G8B8A8"};
        for(int k=0;k<4;k++){UINT fl=0; hr=IDXGIOutput3_CheckOverlaySupport((IDXGIOutput3*)o6,fm[k],(IUnknown*)dev,&fl);
          UINT cs=0; HRESULT hr2=IDXGIOutput4_CheckOverlayColorSpaceSupport((IDXGIOutput4*)o6,fm[k],DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,(IUnknown*)dev,&cs);
          printf("    overlay %-14s hr=0x%lx flags=0x%x (1=direct,2=scaling)  HDR10-colorspace hr=0x%lx flags=0x%x\n",fn[k],hr,fl,hr2,cs);}}
    }
  }
  return 0;
}
