import {createServer} from 'node:http'
import {readFile,writeFileSync} from 'node:fs'

const types={html:'text/html',svg:'image/svg+xml',png:'image/png',webp:'image/webp',jpg:'image/jpeg',woff2:'font/woff2'}
const server=createServer((req,res)=>{
  const path=req.url.split('?')[0]
  const file=path==='/'?'index.html':path.slice(1)
  if(file!=='index.html'&&!/^assets\/[\w-]+\.(svg|png|webp|jpg|woff2)$/.test(file)){
    res.writeHead(404).end()
    return
  }
  readFile(file,(error,data)=>{
    if(error)res.writeHead(404).end()
    else res.writeHead(200,{'Content-Type':types[file.split('.').pop()]}).end(data)
  })
})
server.listen(Number(process.argv[2]),'127.0.0.1',()=>{
  writeFileSync('.run/port',String(server.address().port))
})
