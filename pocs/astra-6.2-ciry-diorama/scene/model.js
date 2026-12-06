function makeBlock() {
  const mesh = []
  const point = (x, y, z) => [x, y, z]
  const offset = (p, x, y, z) => point(p[0]+x,p[1]+y,p[2]+z)
  function face(points, uv = points, shade = 1, mask = 0) {
    for (let i = 1; i < points.length-1; i++) {
      for (const j of [0,i,i+1]) mesh.push(...points[j],uv[j][0]/1536,uv[j][1]/1024,shade,uv===road?2:uv===roof?3:mask)
    }
  }
  function patch(x,y,w,h) {
    return [[x,y],[x+w,y],[x+w,y+h],[x,y+h]]
  }
  const roof = patch(495,64,36,16)
  const brick = patch(299,134,224,195)
  const dirt = patch(1306,683,40,62)
  const road = patch(740,523,122,26)
  const tile = patch(548,668,17,66)
  function shell(front, back, material, cap, side = material) {
    face(front)
    const xs=front.map(p=>p[0]), ys=front.map(p=>p[1])
    const left=Math.min(...xs), top=Math.min(...ys)
    const width=Math.max(1,Math.max(...xs)-left), height=Math.max(1,Math.max(...ys)-top)
    const rearUV=front.map(([x,y])=>[
      material[0][0]+(x-left)/width*(material[2][0]-material[0][0]),
      material[0][1]+(y-top)/height*(material[2][1]-material[0][1])
    ])
    face(back,rearUV,.78)
    for (let i=0;i<front.length;i++) {
      const j=(i+1)%front.length
      face([front[i],front[j],back[j],back[i]],i===0?cap:side,i===0?.88:.74)
    }
  }
  const streetZ = y => (y-491)*3.6
  function facade(corners, setback) {
    const base = corners.map(([x,y])=>point(x,y,streetZ(y)))
    const top = corners.map(([x,y,t],i)=>point(x,t,base[i][2]+(y-t)*.25))
    for(let i=1;i<base.length;i++) face([top[i-1],top[i],base[i],base[i-1]])
    const far = top.map(p=>offset(p,0,-setback*.25,-setback))
    for(let i=1;i<base.length;i++){
      face([top[i-1],top[i],far[i],far[i-1]],roof,.85)
      face([far[i-1],far[i],offset(base[i],0,-setback*.25,-setback),offset(base[i-1],0,-setback*.25,-setback)],brick,.73)
    }
    for(const i of [0,base.length-1]) face([top[i],far[i],offset(base[i],0,-setback*.25,-setback),base[i]],brick,.84)
  }
  facade([[188,451,164],[298,464,151]],85)
  facade([[293,464,121],[530,487,91],[877,462,130]],154)
  facade([[877,462,131],[929,460,118],[1053,449,138]],120)
  facade([[1053,449,155],[1134,446,151],[1262,433,174]],100)
  function detail(outline, z, depth, material, mask=0) {
    const f=outline.map(([x,y])=>point(x,y,z))
    if (mask) face(f,f,1,mask)
    else shell(f,f.map(p=>offset(p,0,-depth*.25,-depth)),material,material)
  }
  detail([[190,131],[247,127],[247,166],[190,166]],-68,28,brick)
  detail([[805,99],[921,93],[947,98],[947,130],[805,130]],-12,35,brick)
  for(const [x,y,w,h,z] of [[469,58,80,33,43],[722,92,62,31,36],[980,109,33,25,-57],[329,82,60,34,-37]]) detail([[x,y+4],[x+w*.25,y],[x+w,y+5],[x+w,y+h],[x,y+h]],z,23,roof)
  detail([[595,21],[639,2],[678,20],[679,75],[671,78],[676,107],[602,99],[608,78],[597,75]],15,54,roof)
  const slab = [[45,456],[327,519],[469,511],[799,580],[1253,518],[1484,464],[784,354]].map(([x,y])=>point(x,y,streetZ(y)))
  const curb = [[46,455],[325,470],[470,487],[799,483],[1253,446],[1484,464]].map(([x,y])=>point(x,y,streetZ(y)))
  for(let i=0;i<5;i++){
    const a=slab[i],b=slab[i+1]
    face([a,b,curb[i+1],curb[i]])
    face([curb[i],curb[i+1],slab[6]],road,.78)
    face([a,b,offset(b,0,22,-5),offset(a,0,22,-5)])
  }
  const a=point(62,718,-140),b=point(628,1017,355),c=point(1470,699,-135)
  const d=offset(slab[6],0,252,-64)
  face([a,b,c,d],dirt,.52)
  face([a,b,offset(b,0,-53,0),offset(a,0,-42,0)])
  face([b,c,offset(c,0,-50,0),offset(b,0,-53,0)])
  for(const [near,far,lowerNear,lowerFar] of [[slab[0],slab[6],a,d],[slab[6],slab[5],d,c]]){
    for(let i=0;i<12;i++){
      const lerp=(u,v,t)=>u.map((value,j)=>value+(v[j]-value)*t)
      face([lerp(near,far,i/12),lerp(near,far,(i+1)/12),lerp(lowerNear,lowerFar,(i+1)/12),lerp(lowerNear,lowerFar,i/12)],dirt,.88)
    }
  }
  face([a,point(322,851,108),point(328,533,98),slab[0]])
  face([point(1266,777,60),c,slab[5],point(1260,527,60)])
  face([point(322,851,108),b,point(625,963,355),point(528,924,262),point(467,824,225),point(328,740,108)])
  const track=[point(525,926,215),point(625,963,355),point(1264,753,40),point(1246,709,-102)]
  face(track)
  const platform=[point(337,709,-151),point(531,850,194),point(1253,679,-166),point(1080,598,-430)]
  const floorUV=patch(563,790,38,23)
  face(platform,floorUV,.91)
  face([platform[1],platform[2],offset(platform[2],0,56,-10),offset(platform[1],0,73,-10)])
  const wall=[point(492,607,-253),point(1221,543,-491),point(1235,682,-509),point(530,814,-193)]
  face(wall)
  face([point(522,578,-15),point(1251,554,-110),wall[1],wall[0]],roof,.45)
  const frontTrain=[point(945,648,65),point(961,637,67),point(1019,636,91),point(1040,651,104),point(1039,748,80),point(1018,772,72),point(946,745,43)]
  const tail=frontTrain.map(p=>offset(p,209,-43,-268))
  face(frontTrain)
  for(let i=0;i<frontTrain.length;i++) {
    const j=(i+1)%frontTrain.length
    const panel=[frontTrain[i],tail[i],tail[j],frontTrain[j]]
    if(i<4) face(panel)
    else face(panel,patch(1053,645,179,76),.77)
  }
  face(tail,frontTrain,.8)
  for(const [x,y,w,h,z] of [[652,634,26,174,84],[822,626,24,148,18],[511,647,17,154,-58]]) {
    const f=[[x,y],[x+w,y-3],[x+w,y+h],[x,y+h+3]].map(([u,v])=>point(u,v,z))
    shell(f,f.map(p=>offset(p,6,-5,-17)),patch(x,y+12,w,h-17),roof)
  }
  face([point(337,701,-96),point(391,711,-91),point(534,813,149),point(469,820,174)])
  face([point(443,527,5),point(500,526,-8),point(414,703,-77),point(351,698,-68)])
  detail([[947,479],[976,459],[997,445],[1043,442],[1061,451],[1098,461],[1106,484],[1094,496],[1023,509],[957,503]],66,28,patch(980,474,58,17))
  for(const [x,y,w,h,z] of [[444,425,36,76,16],[675,432,33,70,31],[766,686,38,94,39],[611,717,34,63,25],[711,696,35,59,1],[854,674,32,69,-3]]) {
    detail([[x+w*.4,y],[x+w*.66,y],[x+w*.78,y+h*.24],[x+w,y+h*.72],[x+w*.79,y+h],[x+w*.23,y+h],[x,y+h*.7],[x+w*.2,y+h*.27]],z,5,tile)
  }
  for(const [x,y,w,h,z] of [[26,204,170,256,-73],[1160,195,221,246,-193],[1321,269,106,174,-164]]) {
    detail([[x,y+h*.3],[x+w*.48,y],[x+w*.8,y+.05*h],[x+w,y+.4*h],[x+w*.72,y+h*.72],[x+w*.58,y+h],[x+w*.48,y+h],[x+w*.4,y+h*.7],[x,y+h*.58]],z,0,roof,1)
  }
  return new Float32Array(mesh)
}
