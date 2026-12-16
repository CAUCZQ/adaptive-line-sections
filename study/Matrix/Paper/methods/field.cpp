// Read-only multilinear fields. Inputs are built from trusted ALS/FastBox arrays.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
using namespace std;
namespace {
struct Node {
    double cut;
    int left, axis, first, count, need;
    signed char cert, pred;
    char reserved[2];
};
static_assert(sizeof(Node)==32);

inline int lookup(const double* p,int n,double t){
    int a=0,b=n;
    while(b-a>1){int m=(a+b)/2;if(p[3*m]<=t)a=m;else b=m;}
    return p[3*a+(p[3*a]==t?1:2)];
}
inline int axiscode(const double* z,int d,int &i,const double* q){
    auto b=z+int(z[i]);
    while(b[2*d]>=0){
        int l=b[2*d],j=b[2*d+2];
        i=l+(q[j]>=z[int(z[l])+d+j]);
        b=z+int(z[i]);
    }
    auto p=b+2*d;
    if(p[3]<0)return p[3]==-2;
    int m=p[4];p+=5;
    for(int h=0;h<m;h++){
        int a=p[0],n=p[1];p+=2;
        int lab=lookup(p,n,q[a]);if(lab<2)return lab;
        p+=3*n;
    }
    return -1;
}
template<int N>
inline int blend(int d,const double* q,const double* g,const double* v){
    if constexpr (N>0)d=N;
    // g = low[d], high[d], counts[d], offset
    int base=int(g[3*d]),st=1;
    int delta[N==0?256:(1<<N)];delta[0]=0;
    double w[N==0?256:(1<<N)];w[0]=1;
    int n=1;
    for(int j=d-1;j>=0;--j){
        int c=g[2*d+j];
        double range=g[d+j]-g[j];
        double u=range>0?clamp((q[j]-g[j])*(c-1)/range,0.,double(c-1)):0.;
        int a=min(int(u),c-2);
        base+=st*a;
        double r=u-a;
        for(int h=0;h<n;h++){
            delta[h+n]=delta[h]+st;w[h+n]=w[h]*r;w[h]*=1-r;
        }
        n*=2;
        st*=c;
    }
    double y=0;
    for(int h=0;h<n;h++) y+=v[base+delta[h]]*w[h];
    return y>0.;
}
}

// A singleton unresolved endpoint may have zero Lebesgue measure. Include it
// in the interpolation envelope so arbitrary legal point queries remain valid.
extern "C" int field_bounds(const double* z,int d,int n,int* leaf,double* bounds){
    int count=0;
    for(int i=0;i<n;i++){
        auto b=z+int(z[i]);auto p=b+2*d;
        leaf[i]=-1;
        if(p[0]>=0||p[3]<0)continue;
        auto rg=bounds+2*d*count;
        copy(b,b+2*d,rg);
        int m=p[4];p+=5;
        bool active=true;
        for(int h=0;h<m;h++){
            int j=p[0],sz=p[1];p+=2;
            double lo=b[d+j],hi=b[j];
            bool found=false;
            for(int l=0;l<sz;l++){
                if(p[3*l+1]>=2){
                    found=true;lo=min(lo,p[3*l]);hi=max(hi,p[3*l]);
                }
                if(l+1<sz && p[3*l+2]>=2){
                    found=true;lo=min(lo,p[3*l]);hi=max(hi,p[3*l+3]);
                }
            }
            if(!found){active=false;break;}
            rg[j]=lo;rg[d+j]=hi;
            p+=3*sz;
        }
        if(active)leaf[i]=count++;
    }
    return count;
}
extern "C" int field_query(const void* z,int kind,int d,const double* roots,int nr,
                  const int* leaf,const double* grid,const double* values,
                  const double* q,int n,int only_cert,signed char* out){
    for(int t=0;t<n;t++,q+=d){
        int i=0;
        for(;i<nr;i++){
            auto b=roots+2*d*i;
            int j=0;
            for(;j<d;j++)if(q[j]<b[j] || q[j]>b[d+j])break;
            if(j==d)break;
        }
        if(i==nr)return -1;
        int lab=-1;
        if(kind==1)lab=axiscode((const double*)z,d,i,q);
        if(kind==2){
            auto a=(const Node*)z;
            while(a[i].left>=0)i=a[i].left+(q[a[i].axis]>a[i].cut);
            lab=a[i].cert;
        }
        if(lab>=0||only_cert){out[t]=lab;continue;}
        if(leaf[i]<0)return -2;
        auto g=grid+leaf[i]*(3*d+1);
        out[t]=d==2?blend<2>(d,q,g,values):(d==4?blend<4>(d,q,g,values):blend<0>(d,q,g,values));
    }
    return 0;
}

// Exact bitwise coordinate coalescence. Boundaries shared by adjacent dyadic
// boxes are common; never coalesce merely close vertices.
extern "C" int field_unique(const double* x,int n,int d,int* ids,int* inv){
    int side=1;while(side<2*n)side*=2;
    try {
        vector<int> slots(side,-1);
        int used=0;
        for(int i=0;i<n;i++){
            auto p=x+i*d;
            uint64_t hash=837541ULL;
            for(int j=0;j<d;j++){
                uint64_t bits; memcpy(&bits,p+j,sizeof(uint64_t));
                bits^=bits>>30;bits*=0xbf58476d1ce4e5b9ULL;
                bits^=bits>>27;bits*=0x94d049bb133111ebULL;
                hash=(hash*1099511628211ULL)^(bits^(bits>>31));
            }
            int z=hash&(side-1);
            while(slots[z]!=-1 && memcmp(p,x+ids[slots[z]]*d,d*sizeof(double))) z=(z+1)&(side-1);
            if(slots[z]==-1){slots[z]=used;ids[used++]=i;}
            inv[i]=slots[z];
        }
        return used;
    } catch(...){return -1;}
}
