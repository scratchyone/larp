// fxcrun <dll> <src.hlsl> <entry> <target> <out.dxbc> [asm.txt]
// D3DCompile(src, len, "larp", NULL, NULL, entry, target, 0, 0) exactly as
// larp-gpu's host::compile calls it, then D3DDisassemble for reading.
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct Blob Blob;
typedef struct {
    HRESULT (__stdcall *QueryInterface)(Blob *, const void *, void **);
    ULONG (__stdcall *AddRef)(Blob *);
    ULONG (__stdcall *Release)(Blob *);
    void *(__stdcall *GetBufferPointer)(Blob *);
    SIZE_T (__stdcall *GetBufferSize)(Blob *);
} BlobVtbl;
struct Blob { BlobVtbl *v; };

typedef HRESULT (__stdcall *Compile)(const void *, SIZE_T, const char *, const void *, void *, const char *,
                                     const char *, UINT, UINT, Blob **, Blob **);
typedef HRESULT (__stdcall *Disasm)(const void *, SIZE_T, UINT, const char *, Blob **);

int main(int argc, char **argv) {
    if (argc < 6) return 2;
    HMODULE m = LoadLibraryA(argv[1]);
    if (!m) { fprintf(stderr, "load failed\n"); return 3; }
    Compile compile = (Compile)GetProcAddress(m, "D3DCompile");
    Disasm disasm = (Disasm)GetProcAddress(m, "D3DDisassemble");
    FILE *f = fopen(argv[2], "rb");
    if (!f) return 4;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *src = malloc(n); fread(src, 1, n, f); fclose(f);
    Blob *code = NULL, *err = NULL;
    HRESULT hr = compile(src, n, "larp", NULL, NULL, argv[3], argv[4], 0, 0, &code, &err);
    if (err) fprintf(stderr, "%.*s", (int)err->v->GetBufferSize(err), (char *)err->v->GetBufferPointer(err));
    if (FAILED(hr)) return 5;
    FILE *o = fopen(argv[5], "wb");
    fwrite(code->v->GetBufferPointer(code), 1, code->v->GetBufferSize(code), o); fclose(o);
    if (argc > 6 && disasm) {
        Blob *text = NULL;
        if (SUCCEEDED(disasm(code->v->GetBufferPointer(code), code->v->GetBufferSize(code), 0, NULL, &text))) {
            FILE *a = fopen(argv[6], "wb");
            fwrite(text->v->GetBufferPointer(text), 1, text->v->GetBufferSize(text) - 1, a); fclose(a);
        }
    }
    return 0;
}
