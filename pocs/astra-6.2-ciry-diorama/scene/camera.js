async function openScene() {
  const canvas=document.querySelector('canvas')
  const poster=document.querySelector('img')
  const nav=document.querySelector('nav')
  const gl=canvas.getContext('webgl',{alpha:false,antialias:true})
  if(!gl) throw Error('WebGL is unavailable. Showing the original artwork.')
  await poster.decode()
  const program=gl.createProgram()
  function shader(type,source) {
    const shader=gl.createShader(type)
    gl.shaderSource(shader,source)
    gl.compileShader(shader)
    if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader))
    gl.attachShader(program,shader)
  }
  shader(gl.VERTEX_SHADER,`
    attribute vec3 pos;
    attribute vec2 uv, material;
    uniform vec2 angles, scale, pan;
    varying vec2 tex, surface; varying vec3 local;
    void main(){
      vec3 p=vec3(pos.x-768.,512.-pos.y,pos.z);
      float c=.9701425,s=.2425356;
      vec3 w=vec3(p.x,c*p.y+s*p.z,-s*p.y+c*p.z);
      float a=angles.x,b=angles.y+.244979;
      vec3 q=vec3(cos(a)*w.x+sin(a)*w.z,w.y,-sin(a)*w.x+cos(a)*w.z);
      vec2 xy=vec2(q.x,cos(b)*q.y-sin(b)*q.z);
      gl_Position=vec4((xy+pan)*scale,-(sin(b)*q.y+cos(b)*q.z)/3500.,1.);
      tex=uv;surface=material;local=w;
    }`)
  shader(gl.FRAGMENT_SHADER,`
    precision mediump float;
    varying vec2 tex,surface; varying vec3 local;
    uniform sampler2D artwork;
    void main(){
      vec3 color=texture2D(artwork,tex).rgb;
      if(surface.y>.5 && surface.y<1.5 && color.r<color.b*1.12 && color.r<.25) discard;
      if(surface.y>1.5){
        vec2 pos=local.xz;
        float grain=fract(sin(dot(floor(mod(pos,256.)),vec2(.129,1.73)))*437.1);
        float seam=step(.978,fract(pos.x/54.))*step(2.5,surface.y);
        vec3 base=surface.y>2.5?vec3(.19,.20,.21):vec3(.16,.155,.15);
        color=base*(.89+.15*grain-.2*seam)+color*.09;
      }
      gl_FragColor=vec4(color*surface.x,1.);
    }`)
  gl.linkProgram(program)
  if(!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program))
  gl.useProgram(program)
  const model=makeBlock()
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer())
  gl.bufferData(gl.ARRAY_BUFFER,model,gl.STATIC_DRAW)
  for(const [name,size,offset] of [['pos',3,0],['uv',2,3],['material',2,5]]) {
    const location=gl.getAttribLocation(program,name)
    gl.enableVertexAttribArray(location)
    gl.vertexAttribPointer(location,size,gl.FLOAT,false,28,offset*4)
  }
  const texture=gl.createTexture()
  gl.bindTexture(gl.TEXTURE_2D,texture)
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGB,gl.RGB,gl.UNSIGNED_BYTE,poster)
  for(const axis of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D,axis,gl.CLAMP_TO_EDGE)
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR)
  gl.enable(gl.DEPTH_TEST)
  gl.clearColor(.031,.047,.07,1)
  const angles=gl.getUniformLocation(program,'angles'),scale=gl.getUniformLocation(program,'scale'),pan=gl.getUniformLocation(program,'pan')
  let yaw=0,pitch=0,zoom=1,x=0,y=0
  const clamp=(v,min,max)=>Math.min(max,Math.max(min,v))
  const fit=()=> Math.min(canvas.clientWidth/1536,canvas.clientHeight/1024)
  function draw(){
    zoom=clamp(zoom,.45,6)
    pitch=clamp(pitch,-.8,1.16)
    const ratio=Math.min(devicePixelRatio,2)
    const w=Math.round(canvas.clientWidth*ratio),h=Math.round(canvas.clientHeight*ratio)
    if(canvas.width!==w || canvas.height!==h){canvas.width=w;canvas.height=h}
    gl.viewport(0,0,w,h)
    gl.uniform2f(angles,yaw,pitch)
    gl.uniform2f(scale,2*fit()*zoom/canvas.clientWidth,2*fit()*zoom/canvas.clientHeight)
    gl.uniform2f(pan,x,y)
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT)
    gl.drawArrays(gl.TRIANGLES,0,model.length/7)
    poster.hidden=yaw!==0 || pitch!==0 || zoom!==1 || x!==0 || y!==0
  }
  function reset(){yaw=pitch=x=y=0;zoom=1;draw()}
  function move(dx,dy,panning){
    if(panning){x+=dx/(fit()*zoom);y-=dy/(fit()*zoom)}
    else {yaw+=dx*.006;pitch+=dy*.005}
    draw()
  }
  const touches=new Map()
  canvas.onpointerdown=e=>{
    canvas.focus()
    canvas.setPointerCapture(e.pointerId)
    touches.set(e.pointerId,[e.clientX,e.clientY])
  }
  canvas.onlostpointercapture=e=>touches.delete(e.pointerId)
  canvas.oncontextmenu=e=>e.preventDefault()
  canvas.onpointermove=e=>{
    const last=touches.get(e.pointerId)
    if(!last)return
    const other=[...touches.entries()].find(([id])=>id!==e.pointerId)
    touches.set(e.pointerId,[e.clientX,e.clientY])
    if(other){
      const [ox,oy]=other[1]
      zoom*=Math.hypot(e.clientX-ox,e.clientY-oy)/Math.max(1,Math.hypot(last[0]-ox,last[1]-oy))
    }
    move(e.clientX-last[0],e.clientY-last[1],other || e.shiftKey || e.buttons===2)
  }
  canvas.addEventListener('wheel',e=>{e.preventDefault();zoom*=Math.exp(-clamp(e.deltaY,-400,400)*.0016);draw()},{passive:false})
  canvas.onkeydown=e=>{
    const arrows={ArrowLeft:[-12,0],ArrowRight:[12,0],ArrowUp:[0,-12],ArrowDown:[0,12]}
    if(arrows[e.key]) move(...arrows[e.key],e.shiftKey)
    else if(e.key==='Home')reset()
    else if(['+','=','-'].includes(e.key)){zoom*=e.key==='-'?1/1.2:1.2;draw()}
    else return
    e.preventDefault()
  }
  nav.onclick=e=>{
    const action=e.target.dataset.action
    if(action==='reset')reset()
    if(action==='left'||action==='right')move(action==='left'?-35:35,0,false)
    if(action==='in'||action==='out'){zoom*=action==='in'?1.25:.8;draw()}
  }
  new ResizeObserver(draw).observe(canvas)
  draw()
  nav.hidden=false
  document.querySelector('#hint').textContent='Drag to orbit · Shift-drag to pan'
}
openScene().catch(error=>{
  const status=document.createElement('p')
  status.textContent=error.message
  document.querySelector('main').append(status)
})
