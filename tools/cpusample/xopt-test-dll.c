#include <stdio.h>
#include <string.h>
#include <windows.h>
#include "sqlite3.h"
static char *buf; static int cap, len;
static int cb(void*u,int n,char**v,char**c){for(int i=0;i<n;i++)len+=snprintf(buf+len,cap-len,"%s%s",v[i]?v[i]:"NULL",i+1<n?"|":"\n");return 0;}
__declspec(dllexport) int run(char*out,int c){buf=out;cap=c;len=0;sqlite3*db;sqlite3_open(":memory:",&db);char*e=0;
const char*sql=
"create table t(a integer primary key,b text,c real);"
"with recursive r(x) as (select 1 union all select x+1 from r where x<20000) insert into t select x, printf('v%d',x*7%1000), x*1.5/7 from r;"
"create index ib on t(b);"
"select count(*),sum(c),min(b),max(b) from t;"
"select b,count(*),round(avg(c),6) from t group by b order by 2 desc,1 limit 8;"
"select group_concat(a,',') from (select a from t where a%997=0);"
"select json_object('n',count(*),'s',total(a)) from t;"
"with recursive f(n,v) as (select 1,1 union all select n+1,(v*31+n)%1000003 from f where n<5000) select max(v),sum(v) from f;";
if(sqlite3_exec(db,sql,cb,0,&e)!=0){len+=snprintf(buf+len,cap-len,"err %s\n",e);}
sqlite3_close(db);return len;}
__declspec(noinline) static int leaf(volatile int*p,int n){ if(n==0) return *p; return n; }
__declspec(noinline) static int mid(volatile int*p,int n){ int a[8]; for(int i=0;i<8;i++)a[i]=n+i; int r = n>0 ? mid(p,n-1) : leaf(p,0); return r + a[n&7]; }
__declspec(dllexport) int seh_test(int depth){ __try { return mid((volatile int*)0, depth); } __except(EXCEPTION_EXECUTE_HANDLER) { return -12345; } }
