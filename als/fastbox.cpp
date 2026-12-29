// Best-first longest-side M4. Closed balls, lower-index roots and left-closed ties.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <vector>
#include <stdexcept>

namespace {
using namespace std;
struct Node {
    double cut=0;
    int left=-1, axis=-1, first=0, count=0, need=0;
    signed char cert=-1, pred=0;
    char reserved[2]={0,0};
};
static_assert(sizeof(Node)==32);
struct Work {
    vector<double> bounds;
    vector<int> ids;
    double mass=0;
};
struct Tree {
    vector<Node> nodes;
    vector<int> candidates;
    vector<double> unresolved; // cumulative normalized mass, lower corner, upper corner
    vector<Work> work;
    priority_queue<pair<double,int>> queue;
    const double* x;
    const int *period;
    int d;
    double rho, test_lo, test_hi;
    long long checks=0;
    int build(const double *b, double mass, int need, const vector<int>& pool) {
        const int id=nodes.size();
        nodes.emplace_back();
        work.emplace_back();
        Node& n=nodes.back();
        Work& w=work.back();
        w.mass=mass;
        int midHits=0;
        vector<double> center(d),half(d);
        for(int a=0;a<d;a++) {
            center[a]=(b[a]+b[a+d])*.5;
            half[a]=(b[a+d]-b[a])*.5;
        }
        // Parent balls that contain this whole node already contribute to need.
        w.ids.reserve(pool.size());
        for(int i:pool) {
            ++checks;
            const double* xi=x+i*d;
            double near=0,far=0,middle=0;
            for(int a=0;a<d;a++) {
                double delta=abs(center[a]-xi[a]);
                if(period[a])delta=min(delta,1.-delta);
                const double u=max(delta-half[a],0.);
                const double v=period[a]?min(delta+half[a],.5):delta+half[a];
                near+=u*u;
                far+=v*v;
                middle+=delta*delta;
            }
            if(near>test_hi)continue;
            if(far<test_lo) {
                if(--need<=0)break;
            } else {
                w.ids.push_back(i);
                middle=sqrt(middle);
                midHits+=middle<=rho;
            }
        }
        n.need=need;
        n.pred=midHits<need;
        if(need<=0)n.cert=0;
        else if(int(w.ids.size())<need)n.cert=1;
        if(n.cert>=0)vector<int>().swap(w.ids);
        else {
            w.bounds.assign(b,b+2*d);
            queue.push({mass,-id});
        }
        return id;
    }
    void fit(const double *boxes,const double *mass,int roots,int n,int k,int budget,double *out) {
        nodes.reserve(budget);
        work.reserve(budget); // parent references below remain valid
        vector<int> all(n);iota(all.begin(),all.end(),0);
        for(int i=0;i<roots;i++)build(boxes+2*d*i,mass[i],k,all);
        while(!queue.empty() && int(nodes.size())+2<=budget) {
            int id=-queue.top().second;
            queue.pop();
            Work &w=work[id];Node &p=nodes[id];
            auto& b=w.bounds;
            int j=0;
            for(int a=1;a<d;a++)if(b[d+a]-b[a]>b[d+j]-b[j])j=a;
            p.cut=.5*(b[j]+b[j+d]);
            if(p.cut<=b[j]||p.cut>=b[j+d])throw runtime_error("resolution exhausted");
            p.left=nodes.size();p.axis=j;
            double high=b[j+d];
            b[j+d]=p.cut;
            build(b.data(),.5*w.mass,p.need,w.ids);
            b[j]=p.cut;b[j+d]=high;
            build(b.data(),.5*w.mass,p.need,w.ids);
            vector<int>().swap(w.ids);
            vector<double>().swap(w.bounds);
        }
        long double gap=0, W=0, estimate=0;
        for(size_t i=0;i<nodes.size();i++) {
            Node& n=nodes[i];
            if(n.left>=0)continue;
            auto& w=work[i];
            if(n.pred)estimate+=w.mass;
            if(n.cert==1)gap+=w.mass;
            else if(n.cert<0) {
                W+=w.mass;
                unresolved.push_back(double(W));
                unresolved.insert(unresolved.end(),w.bounds.begin(),w.bounds.end());
                if(candidates.size()+w.ids.size()>size_t(numeric_limits<int>::max()))throw length_error("index overflow");
                n.first=candidates.size();n.count=w.ids.size();
                candidates.insert(candidates.end(),w.ids.begin(),w.ids.end());
            }
        }
        out[0]=double(gap);out[1]=double(gap+W);out[2]=double(estimate);
        out[3]=nodes.size();out[4]=candidates.size();out[5]=unresolved.size();out[6]=checks;
    }
};
template<int Dim,int Circular>
inline bool exact_gap(const double* q,const double* x,const int* ids,int n,int need,
                      int d,const int* period,double rho) {
    if constexpr(Dim) d=Dim;
    for(int i=0;i<n;i++){
        const double* xi=x+d*ids[i];
        double sq=0;
        for(int j=0;j<d;j++){
            double s=abs(q[j]-xi[j]);
            if(Circular==-1?period[j]:(Circular==1&&j==0))s=min(s,1.-s);
            sq+=s*s;
        }
        if(sqrt(sq)<=rho && --need==0)return false;
        if(need>n-i-1)return true;
    }
    return true;
}
} // namespace
extern "C" void* fb_build(const double*x,int n,int d,const double*boxes,const double*mass,int roots,
             const int*period,int k,double rho,int budget,double*out) {
    try {
        Tree t;
        double eps=64*numeric_limits<double>::epsilon()*(1+d+abs(rho));
        t.test_hi=(rho+eps)*(rho+eps);
        t.test_lo=max(0.,rho-eps)*max(0.,rho-eps);
        t.x=x;t.d=d;t.period=period;t.rho=rho;
        t.fit(boxes,mass,roots,n,k,budget,out);
        size_t un=t.unresolved.size()*sizeof(double),nn=t.nodes.size()*sizeof(Node),cn=t.candidates.size()*sizeof(int);
        char*p=static_cast<char*>(malloc(nn+un+cn));
        if(!p)return nullptr;
        memcpy(p,t.nodes.data(),nn);
        if(un)memcpy(p+nn,t.unresolved.data(),un);
        if(cn)memcpy(p+nn+un,t.candidates.data(),cn);
        return p;
    } catch(...) {return nullptr;}
}
extern "C" void fb_free(void*p){free(p);}
extern "C" int fb_query(const Node *nodes,const int*ids,const double*x,int d,
           const double *boxes,int roots,const int *period,double rho,
           const double*q,int n,int mode,signed char*out){
    int circ=0;
    for(int a=0;a<d;a++)if(period[a])circ=a==0?1:-1;
    for(int i=0;i<n;i++){
        const double* v=q+i*d;
        int k=0;
        for(;k<roots;k++){
            const double*b=boxes+k*2*d;
            int j=0;
            for(;j<d;j++)if(v[j]<b[j]||v[j]>b[d+j])break;
            if(j==d)break;
        }
        if(k==roots)return -1;
        while(nodes[k].left>=0)k=nodes[k].left+(v[nodes[k].axis]>nodes[k].cut);
        const Node&p=nodes[k];
        if(mode==0)out[i]=p.pred;
        else if(mode==1 || p.cert>=0)out[i]=p.cert;
        else {
            const int* list=ids+p.first;
            if(d==2 && circ==0)out[i]=exact_gap<2,0>(v,x,list,p.count,p.need,d,period,rho);
            else if(d==2 && circ==1)out[i]=exact_gap<2,1>(v,x,list,p.count,p.need,d,period,rho);
            else if(d==4 && circ==0)out[i]=exact_gap<4,0>(v,x,list,p.count,p.need,d,period,rho);
            else out[i]=exact_gap<0,-1>(v,x,list,p.count,p.need,d,period,rho);
        }
    }
    return 0;
}
