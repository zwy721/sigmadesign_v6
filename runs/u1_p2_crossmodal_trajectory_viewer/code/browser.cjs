'use strict';
const {chromium}=require(process.env.PW_DIR||'playwright');
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url'),{createHash}=require('node:crypto');
const file=path.resolve('crossmodal_trajectory_viewer.html');
const digest=createHash('sha256').update(fs.readFileSync(file)).digest('hex');
(async()=>{
 const browser=await chromium.launch({args:['--disable-gpu','--disable-background-networking']});
 const page=await browser.newPage({viewport:{width:1440,height:900},offline:true,locale:'zh-CN'});
 const requests=[],errors=[],cases=[];
 page.on('pageerror',e=>{errors.push(e.message);console.error(e)});
 page.on('request',r=>{if(!r.url().startsWith('file:'))requests.push(r.url())});
 page.on('console',e=>{if(e.type()==='error')errors.push(e.text())});
 page.setDefaultTimeout(4000);
 const capture=label=>page.screenshot({path:'.work/'+label+'.png',fullPage:true});
 const wait=()=>page.evaluate(()=>new Promise(go=>requestAnimationFrame(()=>requestAnimationFrame(()=>go()))));
 const state=()=>page.evaluate(()=>({frame:idx,case:ci,g:active(),pin,hover,atoms:hitList.length,
     count:m.z.length,phase:f.phase,n:c.frames.length,ref:opts.ref,cpk:opts.cpk,rate,playing,scale3,scale2,
     matrix:JSON.stringify(rot),body:document.documentElement.scrollWidth}));
 try{
   await page.goto(pathToFileURL(file).href,{waitUntil:'load'});
   await wait();await capture('desktop');
   const boot=await page.evaluate(()=>performance.getEntriesByType('navigation')[0].loadEventEnd);
   assert.equal(await page.locator('.tab').count(),5);
   for(let j=0;j<5;j++){
     await page.locator('.tab').nth(j).click();await wait();
     const s=await state();
     assert.equal(s.case,j);assert.equal(s.atoms,s.count);
     if(j===2||j===4)await capture('case'+j);
     const result=await page.evaluate(()=>{
       const counts=[],phases=[],hashes=new Set(),ms=[];
       for(let k=0;k<c.frames.length;k++){
         display(k);const start=performance.now();render();ms.push(performance.now()-start);
         counts.push(hitList.length);phases.push(f.phase);
         if(document.querySelectorAll('#phases .on').length!==1)throw Error('stage highlight');
         if(hitList.length!==f.x.length||$('numbers').textContent.includes('NaN'))throw Error('frame mismatch');
         if(m.cards.length!==$('cards').children.length)throw Error('card count');
         const p=ctx.getImageData(0,0,canvas.width,canvas.height).data;
         let h=0,filled=0;
         for(let i=3;i<p.length;i+=388){h=((h<<5)-h+p[i-1])|0;if(p[i])filled++}
         if(filled<45)throw Error('blank canvas');
         hashes.add(h);
       }
       return {id:c.id,frames:counts.length,distinct_canvas:hashes.size,atoms:counts.at(-1),
          render_ms_median:+ms.sort((a,b)=>a-b)[Math.floor(ms.length/2)].toFixed(3)};
     });
     console.log(result);cases.push(result);
     assert.ok(result.distinct_canvas>=result.frames-2);
     await page.click('#pieces');await page.locator('.card').first().hover();await wait();
     assert.equal((await state()).g,0);
     if(j===4)await capture('cards');
     await page.locator('.card').first().click();await page.mouse.move(3,3);await wait();
     assert.equal((await state()).pin,0);
     await page.click('#map');assert.equal(await page.locator('.halo.hot').count(),1);
     await page.keyboard.press('Escape');
     await page.locator('.targets circle').first().hover({force:true});await wait();
     assert.equal((await state()).g,0);
     await page.mouse.move(3,3);
     const hit=await page.evaluate(()=>{
       const b=canvas.getBoundingClientRect();
       const p=hitList.slice().reverse().find(v=>v[0]>50&&v[1]>70&&v[0]<b.width-50&&v[1]<b.height-45);
       return [p[0]+b.left,p[1]+b.top,p[3]];
     });
     await page.mouse.move(hit[0],hit[1]);await wait();
     assert.equal((await state()).g,hit[2]);
     assert.equal(await page.locator('.halo.hot').count(),1);
     await page.mouse.click(hit[0],hit[1]);await page.mouse.move(3,3);
     assert.equal((await state()).pin,hit[2]);await page.keyboard.press('Escape');
     for(const id of ['pocket','phys','cpk',...(j?['ref']:[])]){
       await page.click('#'+id);await wait();
       assert.equal(await page.locator('#'+id).getAttribute('aria-pressed'),String(['ref','cpk'].includes(id)));
     }
     if(j===3)await capture('reference');
     await page.click('#in3');assert.ok((await state()).scale3>1);
     await page.click('#fit3');await page.click('#in2');assert.ok((await state()).scale2>1);
     await page.click('#fit2');await page.click('#start');await page.click('#next');
     assert.equal((await state()).frame,1);
     await page.keyboard.press('ArrowLeft');assert.equal((await state()).frame,0);
     await page.click('#end');assert.equal((await state()).frame,s.n-1);
     if(j===0){
       await page.click('#pocket');await page.click('#frag');
       for(const n of [0,3,27,28]){
         await page.locator('#seek').fill(String(n));await wait();await capture('u1_'+n);
       }
     }
   }
   await page.click('#speed');assert.equal((await state()).rate,2);
   await page.click('#play');await page.waitForTimeout(600);await page.click('#play');
   const played=await state();assert.ok(!played.playing&&played.frame>=1);
   await page.click('#trendTitle');
   const plot=await page.locator('#trend').boundingBox();
   await page.mouse.click(plot.x+plot.width*.8,plot.y+20);
   assert.equal((await state()).frame,14);
   await page.locator('#seek').fill('17');assert.equal((await state()).frame,17);
   await page.click('#help');assert.ok(await page.locator('#guide').isVisible());await page.click('#close');
   const b=await page.locator('#scene').boundingBox(),x=b.x+b.width/2,y=b.y+b.height/2;
   const before=await state();
   await page.mouse.move(x,y);await page.keyboard.down('Shift');await page.mouse.down();
   await page.mouse.move(x+12,y+23,{steps:4});await page.mouse.up();await page.keyboard.up('Shift');
   assert.ok(await page.evaluate(()=>Math.abs(pan3[0])>1&&Math.abs(pan3[1])>1));await page.click('#fit3');
   await page.mouse.move(x,y);await page.mouse.down();await page.mouse.move(x+65,y-41,{steps:6});await page.mouse.up();
   assert.notEqual((await state()).matrix,before.matrix);
   const perf=await page.evaluate(async()=>{
     choose(4);const intervals=[];
     for(let i=0;i<65;i++){
       const time=await new Promise(ok=>requestAnimationFrame(ok));spin(.019,.012);
       if(i>=5)intervals.push(time);
     }
     return +(59000/(intervals.at(-1)-intervals[0])).toFixed(1);
   });
   const widths=[];
   for(const [width,height] of [[1280,720],[1024,768],[390,844]]){
     await page.setViewportSize({width,height});await wait();await capture('w'+width);
     const s=await state();widths.push([width,s.body]);assert.ok(s.body<=width);
   }
   assert.deepEqual(errors,[]);assert.deepEqual(requests,[]);
   const qa={sha256:digest,browser:'Chromium '+browser.version(),local_file:true,offline:true,
     network_requests:requests,errors,cases,viewport_and_document_widths:widths,
     load_ms:+boot.toFixed(1),rotation_fps_headless:perf,control_tests:['tabs','all frames','2D hover','3D hover & pin',
       'fragment cards','zoom','pan','rotation','overlay','CPK','pocket','diagnostics','keyboard','speed','play/pause',
       'step and jump','range','trend','guide','mobile width']};
   fs.writeFileSync('.work/browser.json',JSON.stringify(qa,null,2)+'\n');
   console.log('OK',perf,boot);
 }catch(e){await capture('failure');console.error(errors,requests);throw e}
 finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
