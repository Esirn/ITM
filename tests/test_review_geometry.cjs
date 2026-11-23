const test=require('node:test'),assert=require('node:assert/strict');
const geometry=require('../src/itm/demo/static/review-geometry.js');
const close=(a,b)=>assert(Math.abs(a-b)<1e-10,`${a} != ${b}`);
test('above-body and planar views agree for world basis at multiple yaw angles',()=>{
 for(const yaw of [0,-.7,Math.PI/2,Math.PI])for(const point of [[1,0,0],[0,0,1],[2,7,-3]]){
  const a=geometry.project(point,yaw,Math.PI/2),b=geometry.planar(point,yaw);close(a[0],b[0]);close(a[1],b[1]);
 }
 const fit=geometry.fit([[0,0],[1,-1]],100,100);
 assert(fit.point(geometry.planar([1,0,0],0))[0]>fit.point([0,0])[0]);
 assert(fit.point(geometry.planar([0,0,1],0))[1]>fit.point([0,0])[1]);
});
test('trajectory fit preserves equal metre scales and a shared origin',()=>{
 const fit=geometry.fit([[0,0],[2,3]],120,80),zero=fit.point([0,0]);
 close(fit.point([1,0])[0]-zero[0],zero[1]-fit.point([0,1])[1]);
 const first=fit.point([.2,.3]),second=fit.point([.2,.3]);assert.deepEqual(first,second);
});
test('inset follows joint15 even when pelvis moves independently',()=>{
 const pose=()=>Array.from({length:22},()=>[0,0,0]);const a=pose(),b=pose();a[15]=[1,2,3];b[15]=[2,2,4];b[0]=[50,0,80];
 const path=geometry.headPaths([{motion:[a,b]}],0)[0];assert.deepEqual(path,[[1,-3],[2,-4]]);
});
