/* Shared right-handed camera projection for skeletons and head trajectory plots. */
(function(root){
 'use strict';
 function rotateXZ(point,yaw){return [point[0]*Math.cos(yaw)-point[2]*Math.sin(yaw),point[0]*Math.sin(yaw)+point[2]*Math.cos(yaw)];}
 function project(point,yaw,pitch){const [x,z]=rotateXZ(point,yaw);return [x,point[1]*Math.cos(pitch)-z*Math.sin(pitch)];}
 // At the above-body view, +rotated Z points down on screen. Same camera as project.
 function planar(point,yaw){const [x,z]=rotateXZ(point,yaw);return [x,-z];}
 function fit(points,width,height,{padding=8,minSpan=.05,maxScale=Infinity}={}){
  const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
  const minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
  const scale=Math.min((width-2*padding)/Math.max(maxX-minX,minSpan),(height-2*padding)/Math.max(maxY-minY,minSpan),maxScale);
  const middle=[(minX+maxX)/2,(minY+maxY)/2];
  return {scale,middle,point:p=>[width/2+(p[0]-middle[0])*scale,height/2-(p[1]-middle[1])*scale]};
 }
 function headPaths(panels,yaw){return panels.map(panel=>panel.motion.map(pose=>planar(pose[15],yaw)));}
 const api={rotateXZ,project,planar,fit,headPaths};root.ITMReviewGeometry=api;
 if(typeof module!=='undefined'&&module.exports)module.exports=api;
})(globalThis);
