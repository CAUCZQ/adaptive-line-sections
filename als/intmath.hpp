#pragma once
#include <cstdint>
#include <cmath>
#include <cassert>
struct UInt256 {
  uint64_t d[4];
  UInt256(uint64_t v=0):d{v,0,0,0}{}
  UInt256& operator*=(uint64_t y){
    __uint128_t c=0;
    for(int i=0;i<4;i++){c+=(__uint128_t)d[i]*y;d[i]=c;c>>=64;}
    assert(!c);return *this;
  }
  UInt256& operator+=(const UInt256& y){
    __uint128_t c=0;
    for(int i=0;i<4;i++){c+=(__uint128_t)d[i]+y.d[i];d[i]=c;c>>=64;}
    assert(!c);return *this;
  }
  UInt256& operator-=(const UInt256& y){
    uint64_t b=0;
    for(int i=0;i<4;i++){__uint128_t r=((__uint128_t)1<<64)+d[i]-y.d[i]-b;d[i]=r;b=1-(r>>64);}
    assert(!b);return *this;
  }
  friend bool operator<(const UInt256&a,const UInt256&b){
    for(int i=3;i>=0;i--)if(a.d[i]!=b.d[i])return a.d[i]<b.d[i];return false;
  }
  friend bool operator==(const UInt256&a,const UInt256&b){
    for(int i=0;i<4;i++)if(a.d[i]!=b.d[i])return false;return true;
  }
  friend UInt256 operator+(UInt256 a,const UInt256&b){return a+=b;}
  friend UInt256 operator-(UInt256 a,const UInt256&b){return a-=b;}
  friend UInt256 operator*(UInt256 a,uint64_t b){return a*=b;}
};
inline uint64_t isqroot(__uint128_t v){
    uint64_t a=std::sqrt((double)v);
    while((__uint128_t)a*a>v)--a;
    while((__uint128_t)(a+1)*(a+1)<=v)++a;
    return a;
}
