import zstandard as z,os,sys
DM=bytes.fromhex('37a430ec')
def programs(b):
  k=b.find(DM); dic=z.ZstdCompressionDict(b[k:k+0x200000]) if k>=0 else None
  out=[];i=0
  while True:
    i=b.find(b'\x28\xb5\x2f\xfd',i)
    if i<0:break
    if not (k<=i<k+0x200000):
      try: out.append(z.ZstdDecompressor(dict_data=dic).decompressobj().decompress(b[i:]))
      except Exception: 
        try: out.append(z.ZstdDecompressor().decompressobj().decompress(b[i:]))
        except Exception: pass
    i+=4
  i=0
  while True:
    i=b.find(b'NVDANVVM',i)
    if i<0:break
    if not (k<=i<k+0x200000): out.append(b[i:])
    i+=8
  return out
if __name__=='__main__':
  for p in sys.argv[1:]:
    b=open(p,'rb').read(); ps=programs(b)
    print(os.path.basename(p),[ (len(x),x.count(b'NVuc')) for x in ps])
