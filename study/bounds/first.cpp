// Ordered peeling of certified outer slabs. Work only on unresolved terminal boxes.
#include <algorithm>
#include <vector>
#include <cmath>
using namespace std;
struct Node {
    double cut;
    int left, axis, first, count, need;
    signed char cert, pred;char reserved[2];
};
struct Edge {double t;int possible,sure;};
extern "C" void peel(const Node* nodes,int nn,const int* ids,const double* in,int d,
        const int* periodic,const double *x,double r,double* out,signed char* sides,double* stats){
    double gained=0,removed=0;long long work=0,lines=0;int leaf=0;
    vector<Edge> events;vector<double> score;
    const double eps=1.e-12*(1+d+r*r);
    for(int h=0;h<nn;h++){
        auto b=nodes[h];
        if(b.left>=0||b.cert>=0)continue;
        auto t=out+2*d*leaf;auto a=sides+2*d*leaf;auto p=in+leaf*(2*d+1)+1;
        leaf++;copy(p,p+2*d,t);
        double vol=1;for(int j=0;j<d;j++)vol*=t[j+d]-t[j];
        for(int j=0;j<1;j++){
            const double l=t[j],u=t[d+j];lines++;
            if(u<=l+1.e-13)continue;
            events.clear();
            events.push_back({l,0,0});events.push_back({u,0,0});
            for(int i=0;i<b.count;i++){
                auto z=x+d*ids[b.first+i];work++;
                double mn=0,mx=0;
                for(int v=0;v<d;v++)if(v!=j){
                    double dif=abs(z[v]-(t[v]+t[v+d])*.5),w=(t[v+d]-t[v])*.5;
                    if(periodic[v])dif=min(dif,1-dif);
                    double lo=max(0.,dif-w),hi=periodic[v]?min(.5,dif+w):dif+w;
                    mn+=lo*lo;mx+=hi*hi;
                }
                auto emit=[&](double value,bool sure){
                    if(value<=0)return;
                    double w=sqrt(value);
                    auto segment=[&](double s,double e){
                        s=max(s,l);e=min(u,e);
                        if(e>s){
                            events.push_back({s,!sure,sure});
                            events.push_back({e,-int(!sure),-int(sure)});
                        }
                    };
                    if(periodic[j]&&w>=.5)segment(l,u);
                    else for(int m=-periodic[j];m<=periodic[j];m++)segment(z[j]+m-w,z[j]+m+w);
                };
                emit(r*r-mn+eps,false);emit(r*r-mx-eps,true);
            }
            sort(events.begin(),events.end(),[](auto &a,auto &b){return a.t<b.t;});
            int poss=0,sure=0,last=-2,first=-2;double low=l,high=u;bool front=true;
            for(size_t i=0;i+1<events.size();i++){
                poss+=events[i].possible;sure+=events[i].sure;
                double b0=events[i].t,b1=events[i+1].t;
                if(b0==b1)continue;
                int code=poss<b.need?1:(sure>=b.need?0:-1);
                if(first==-2)first=code;
                if(code!=first||code==-1)front=false;
                if(front)low=b1;
                if(code!=last)high=b0;
                if(code==-1)high=u;
                last=code;
            }
            // Keep a narrow core on a uniformly certified fibre; no zero-width boxes.
            if(high<=low+1.e-12){
                if(first==last && first>=0 && low==u){low=l+.49*(u-l);high=l+.51*(u-l);}
                else continue;
            }
            double dl=vol*((low-l)/(u-l)),dh=vol*((u-high)/(u-l));
            if(first==1)gained+=dl;
            if(last==1)gained+=dh;
            removed+=dl+dh;vol*=((high-low)/(u-l));
            t[j]=low;t[d+j]=high;a[j]=first;a[d+j]=last;
        }
    }
    stats[0]=gained;stats[1]=removed;stats[2]=work;stats[3]=lines;
}
