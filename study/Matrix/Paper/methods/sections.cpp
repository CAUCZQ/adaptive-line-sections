// Adaptive line-section map, C++17. There is no global mutable search state.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <numeric>
#include <limits>
#include <chrono>
#include <tuple>
#include <queue>
#include <cassert>
#include <cstdlib>
#include <cstring>
using namespace std;
using V=vector<double>;
using I=vector<int>;
struct Event {double t; int band,step;};
struct Profile {
    int j;
    V cuts; // triples (event, label at event, label on right open interval)
    double unresolved=0, gap=0, inferred=0;
    int read(double t)const{
        int a=0,b=cuts.size()/3;
        while(b-a>1){int m=(a+b)/2; if(cuts[3*m]<=t)a=m;else b=m;}
        return int(cuts[3*a+(cuts[3*a]==t?1:2)]);
    }
};
struct Box {
    V lo,hi;
    I ids,axes;
    vector<Profile> p;
    int left=-1,right=-1,split=-1,best=-1;  // best=-2 full gap; -3 full support
    double v=1,g=0,w=0,estimate=0,diam=0;
};
struct Solver{
    const double *x;
    const int *circle;
    int d,k,mode,initial,points;
    double r,tol;
    long long screens=0,scans=0,events=0;
    vector<Box> nodes; V log;
    // Bounds on squared distance in one dimension. Circular maximum may be inside.
    void limits(double z,double a,double b,int j,double &mn,double &mx,double &cen){
        auto dist=[&](double y){double u=abs(z-y);return circle[j]?min(u,1-u):u;};
        double da=dist(a),db=dist(b);
        mn=(z>=a&&z<=b)?0:min(da,db); mx=max(da,db);
        if(circle[j]){double opp=(z>=.5?z-.5:z+.5);if(a<=opp&&opp<=b)mx=.5;}
        cen=dist(.5*(a+b)); mn*=mn;mx*=mx;cen*=cen;
    }
    int longest(const Box &b,bool unswept=false){
        int z=-1;double width=-1;
        for(int j=0;j<d;j++){
            if(unswept && find(b.axes.begin(),b.axes.end(),j)!=b.axes.end())continue;
            if(b.hi[j]-b.lo[j]>width){width=b.hi[j]-b.lo[j];z=j;}
        }
        return z;
    }
    Profile sweep(const Box& b,int j){
        scans++;
        const double a=b.lo[j],h=b.hi[j],width=h-a;
        double half=sqrt(max(0.,b.diam-width*width))*.5;
        vector<Event> e;
        e.reserve(b.ids.size()*6+2);
        e.push_back({a,0,0});e.push_back({h,0,0});
        for(int i:b.ids){
            const double* row=x+i*d;
            double mn=0,mx=0,cc=0;
            for(int l=0;l<d;l++)if(l!=j){
                double u,v,c;limits(row[l],b.lo[l],b.hi[l],l,u,v,c);
                mn+=u;mx+=v;cc+=c;
            }
            auto add=[&](double sq,int band){
                if(sq<0)return;
                double rad=sqrt(sq);
                auto seg=[&](double l,double u){
                    l=max(l,a);u=min(u,h);
                    if(l<=u){e.push_back({l,band,1}); e.push_back({u,band,-1});}
                };
                // Overlapping periodic images form one interval on the whole circle.
                if(circle[j]&&rad>=.5){seg(a,h);return;}
                int p=circle[j];
                for(int z=-p;z<=p;z++)seg(row[j]+z-rad,row[j]+z+rad);
            };
            if(mode==2 || mode==6){
                add((r+half)*(r+half)-cc+tol,0);
                if(r>half)add((r-half)*(r-half)-cc-tol,1);
            }else{
                add(r*r-mn+tol,0);add(r*r-mx-tol,1);
            }
            add(r*r-cc,2);
        }
        events+=e.size();
        sort(e.begin(),e.end(),[](const Event& a,const Event& b){return a.t<b.t;});
        int cnt[3]={}; Profile p; p.j=j;
        auto key=[&](){return cnt[0]<k?1:(cnt[1]>=k?0:2+(cnt[2]<k));};
        int prev=-1;
        for(size_t i=0,z;i<e.size();i=z){
            double t=e[i].t;
            for(z=i;z<e.size() && e[z].t==t;z++)if(e[z].step>0)cnt[e[z].band]++;
            int at=key();
            for(size_t m=i;m<z;m++)if(e[m].step<0)cnt[e[m].band]--;
            int next=key();
            if(at!=prev || next!=prev || t==h)p.cuts.insert(p.cuts.end(),{t,double(at),double(next)});
            prev=next;
        }
        if(mode==5){ // piecewise constant centre readout at equal bin centres, leave certificates intact
            V mid=V(d);for(int l=0;l<d;l++)mid[l]=(b.lo[l]+b.hi[l])*.5;
            V steps;I labels;
            for(int m=0;m<points;m++){
                steps.push_back(a+width*m/points);mid[j]=a+width*(m+.5)/points;
                int count=0;
                for(int i:b.ids){
                    double s=0;for(int l=0;l<d;l++){double t=abs(x[i*d+l]-mid[l]);if(circle[l])t=min(t,1-t);s+=t*t;}
                    count+=s<=r*r;
                }
                labels.push_back(2+(count<k));
            }
            for(size_t z=0;z<p.cuts.size();z+=3)steps.push_back(p.cuts[z]);
            sort(steps.begin(),steps.end()); steps.erase(unique(steps.begin(),steps.end()),steps.end());
            V newcuts;
            for(size_t z=0;z<steps.size();z++){
                double t=steps[z],m=z+1<steps.size()?.5*(t+steps[z+1]):t;
                auto adjust=[&](double u){int y=p.read(u);return y<2?y:labels[min(points-1,max(0,int((u-a)/width*points)))];};
                newcuts.insert(newcuts.end(),{t,double(adjust(t)),double(adjust(m))});
            }
            p.cuts.swap(newcuts);
        }
        for(size_t z=0;z+3<p.cuts.size();z+=3){
            double weight=(p.cuts[z+3]-p.cuts[z])/width;
            int y=p.cuts[z+2];p.unresolved+=weight*(y>=2);p.gap+=weight*(y==1);p.inferred+=weight*(y==3);
        }
        return p;
    }
    void combine(Box &b){
        double u=b.v;b.g=0;b.best=-1;
        double minA=2;
        for(auto &p:b.p){
            b.g+=u*p.gap;u*=p.unresolved;
            if(p.unresolved<minA || (p.unresolved==minA&&p.j<b.best)){
                b.best=p.j;minA=p.unresolved;
            }
        }
        b.w=u; b.estimate=b.g;
        if(u>0)for(auto &p:b.p)if(p.j==b.best)b.estimate+=u*p.inferred/minA;
    }
    Box build(V a,V h,const I& pool,I axes,bool root){
        Box b;b.lo=a;b.hi=h;
        for(int j=0;j<d;j++){b.v*=h[j]-a[j];b.diam+=(h[j]-a[j])*(h[j]-a[j]);}
        int sure=0;
        for(int i:pool){
            screens++;double mn=0,mx=0;
            for(int l=0;l<d;l++){
                double u,v,c;limits(x[i*d+l],a[l],h[l],l,u,v,c);
                mn+=u;mx+=v;
                if(mn>r*r+tol)break;
            }
            if(mn<=r*r+tol){b.ids.push_back(i);if(mx<=r*r-tol)sure++;}
        }
        if(int(b.ids.size())<k){b.estimate=b.g=b.v;b.best=-2;return b;}
        if(sure>=k){b.best=-3;return b;}
        int j=(root&&initial>=0)?initial:longest(b);
        if(mode==1||mode==6)j=axes.empty()?j:axes[0]; // fixed single orientation
        if(find(axes.begin(),axes.end(),j)==axes.end())axes.push_back(j);
        b.axes=axes;
        for(int l:axes)b.p.push_back(sweep(b,l));
        combine(b);return b;
    }
    V run(const double* roots,int nr,int n,int budget,double eps,double threshold){
        double volume=0,w=0,g=0,est=0;
        I ids(n);iota(ids.begin(),ids.end(),0);
        using Q=priority_queue<pair<double,int>>;
        Q mass,diam;
        // Priority affects visit order only. Proof and volume formulas are unchanged.
        auto priority=[&](const Box &b){
            if(mode!=7)return b.w;
            double edge=0,uncert=0;
            for(int j=0;j<d;j++)if(!circle[j]&&(b.lo[j]==0||b.hi[j]==1))edge+=1.;
            // Count also faces of stepped root boxes, without double-counting a coordinate.
            for(int j=0;j<d;j++)if(!circle[j]&&b.lo[j]!=0&&b.hi[j]!=1){
                for(int u=0;u<nr;u++){
                    auto a=roots+2*u*d;bool here=true;
                    for(int h=0;h<d;h++)if(b.lo[h]<a[h]||b.hi[h]>a[h+d])here=false;
                    if(here&&(b.lo[j]==a[j]||b.hi[j]==a[j+d])){edge+=1.;break;}
                }
            }
            double mean=0;
            for(auto &p:b.p)if(p.unresolved>0)mean+=p.inferred/p.unresolved;
            if(!b.p.empty())mean/=b.p.size();
            uncert=4*mean*(1-mean);
            return b.w*(1+.35*edge/d+.5*uncert);
        };
        auto insert=[&](Box&& b){
            int index=nodes.size();
            if(b.w>0){mass.push({priority(b),-index});diam.push({b.diam,-index});}
            w+=b.w;g+=b.g;est+=b.estimate;
            nodes.push_back(move(b));return index;
        };
        for(int i=0;i<nr;i++){
            auto a=roots+2*i*d;
            Box b=build(V(a,a+d),V(a+d,a+2*d),ids,{},true);
            volume+=b.v;insert(move(b));
        }
        auto trace=[&](int t,int action,int index,double gain1,double gain2,double work){
            log.insert(log.end(),{double(t),g/volume,(g+w)/volume,est/volume,double(action),double(index),gain1/volume,gain2/volume,double(scans),double(events),double(screens),work});
        };
        trace(0,0,-1,0,0,0);
        for(int t=1;t<=budget && w>eps*volume;t++){
            if(threshold>=0 && (g>threshold*volume || g+w<=threshold*volume))break;
            bool forced=mode==3 || (mode!=4 && t%8==0);
            Q& queue=forced?diam:mass;
            while(!queue.empty() && nodes[-queue.top().second].left!=-1)queue.pop();
            if(queue.empty())break;
            int i=-queue.top().second;queue.pop();
            Box& b=nodes[i];
            int j=longest(b),a=longest(b,true);
            double m=(b.lo[j]+b.hi[j])*.5;
            if(m<=b.lo[j]||m>=b.hi[j])break;
            auto now=chrono::steady_clock::now();
            V l=b.lo,h=b.hi;l[j]=m;h[j]=m;
            Box c=build(b.lo,h,b.ids,b.axes,false),e=build(l,b.hi,b.ids,b.axes,false);
            double split=b.w-c.w-e.w,axis=-volume; Box add;
            if(!forced && a>=0 && mode!=1 && mode!=6){
                add=b;add.axes.push_back(a);add.p.push_back(sweep(b,a));combine(add);axis=b.w-add.w;
            }
            double ms=chrono::duration<double,milli>(chrono::steady_clock::now()-now).count();
            w-=b.w;g-=b.g;est-=b.estimate;
            // Keep the node identifier when the other heap still has an entry.
            if(axis>max(0.,split)+1e-15*b.v){
                b=move(add);w+=b.w;g+=b.g;est+=b.estimate;
                if(b.w>0)mass.push({priority(b),-i});
                trace(t,1,i,axis,split,ms);
            }else{
                b.left=nodes.size();b.right=b.left+1;b.split=j;
                I().swap(b.ids);vector<Profile>().swap(b.p);
                insert(move(c));insert(move(e));trace(t,forced?3:2,i,axis,split,ms);
            }
        }
        V out={g/volume,(g+w)/volume,est/volume,double(nr),double(nodes.size()),double(log.size()/12)};
        out.insert(out.end(),log.begin(),log.end());size_t p=out.size();out.resize(p+nodes.size());
        for(size_t i=0;i<nodes.size();i++){
            auto &b=nodes[i];out[p+i]=out.size();
            out.insert(out.end(),b.lo.begin(),b.lo.end());out.insert(out.end(),b.hi.begin(),b.hi.end());
            out.insert(out.end(),{double(b.left),double(b.right),double(b.split),double(b.best),double(b.p.size())});
            for(auto &z:b.p){out.push_back(z.j);out.push_back(z.cuts.size()/3);out.insert(out.end(),z.cuts.begin(),z.cuts.end());}
        }
        return out;
    }
};
extern "C" double* train_map(const double* x,int n,int d,const double* roots,int nr,const int* periodic,int k,double r,int budget,int mode,int initial,int points,double eps,double threshold,double tol,long long* size){
    try{
        Solver a{x,periodic,d,k,mode,initial,points,r,tol};
        V t=a.run(roots,nr,n,budget,eps,threshold);*size=t.size();
        double* p=(double*)malloc(t.size()*sizeof(double));if(!p)return nullptr;
        memcpy(p,t.data(),t.size()*sizeof(double));return p;
    }catch(...){return nullptr;}
}
extern "C" void free_map(double* p){free(p);}
extern "C" void query_map(const double* z,int d,const double* q,int n,signed char* out){
    auto offsets=z+6+12*int(z[5]);
    for(int i=0;i<n;i++){
        auto row=q+i*d;int root=0;
        for(;root<int(z[3]);root++){
            auto p=z+int(offsets[root]);int j=0;
            for(;j<d;j++)if(row[j]<p[j] || row[j]>p[j+d])break;
            if(j==d)break;
        }
        if(root==int(z[3])){out[i]=-1;continue;}
        auto p=z+int(offsets[root]);
        while(p[2*d]>=0){
            int l=int(p[2*d]),j=int(p[2*d+2]);
            p=z+int(offsets[row[j]<z[int(offsets[l])+d+j]?l:l+1]);
        }
        p+=2*d;
        int best=p[3],np=p[4],y=best==-2?1:0; p+=5;
        for(int m=0;m<np;m++){
            int j=p[0],a=0,b=p[1],end=b;p+=2;double t=row[j];
            while(b-a>1){int mid=(a+b)/2;if(p[3*mid]<=t)a=mid;else b=mid;}
            int code=p[3*a+(p[3*a]==t?1:2)];
            if(code<2){y=code;break;}
            if(j==best)y=code;
            p+=3*end;
        }
        out[i]=y;
    }
}
