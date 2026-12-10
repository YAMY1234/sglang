import hashlib,json,os,stat,sys
from pathlib import Path
root=Path(sys.argv[1]); expected=sys.argv[2]; files=0; writable=[]
def obj(kind,body):return hashlib.sha1(kind+b' '+str(len(body)).encode()+b'\0'+body).digest()
def tree(path):
 global files
 entries=[]
 for p in path.iterdir():
  st=p.lstat()
  if stat.S_ISDIR(st.st_mode):mode=b'40000'; key=p.name.encode()+b'/'; oid=tree(p)
  else:
   files+=1; key=p.name.encode()
   if p.is_symlink():mode=b'120000';body=os.readlink(p).encode()
   else:
    mode=b'100755' if st.st_mode & 0o111 else b'100644';body=p.read_bytes()
    if st.st_mode & 0o222:writable.append(str(p.relative_to(root)))
   oid=obj(b'blob',body)
  entries.append((key,mode+b' '+p.name.encode()+b'\0'+oid))
 return obj(b'tree',b''.join(v for k,v in sorted(entries)))
actual=tree(root).hex()
print(json.dumps(dict(path=str(root),expected_tree=expected,actual_tree=actual,files=files,writable_files=writable,passed=actual==expected and not writable)))
assert actual==expected and not writable
Path(str(root)+'.tree').write_text(actual+'\n')
