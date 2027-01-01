// Loaded only by the Windows host after the shared, standalone HTML has initialized.
;(() => {
 const bridge = window.chrome.webview
 const post = (action,value,extra={}) => bridge.postMessage({action,value,...extra})
 const modesById = ['auto','speed','standard','deep','autonomous']
 const pages = ['模型','推理','语音与控制','画面','技能','记忆','外观','通用','关于']
 const tabs = ['对话','任务','设置']
 const voices = ['deepseek','openai_realtime','gemini_live']
 const skins = ['orb','black','ragdoll','orange-tabby','calico','tuxedo','siamese','dafeiyu']
 const keyboard = ['65','98','108','macbook']
 const log = $('#log'), task = $('#tasks'), form = $('form')
 const message=el('textarea')
 message.id='msg'
 message.rows=1
 message.autocomplete='off'
 message.setAttribute('aria-label','输入要求，Enter 发送，Shift + Enter 换行')
 $('#msg').replaceWith(message)
 function fitMessage(){
   message.style.height='auto'
   message.style.height=Math.min(112,message.scrollHeight)+'px'
 }
 message.oninput=fitMessage
 message.onkeydown=e=>{
   if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&e.keyCode!==229){
     e.preventDefault()
     if(!e.repeat)form.requestSubmit()
   }
 }
 const notice = el('button'); notice.id='notice'
 const toolbar=el('div','task-shortcuts')
 const receiptNote=el('small','receipt-note')
 receiptNote.setAttribute('role','status')
 const quick=btn('补充当前任务',()=>amend(message,current.plan.task_id),'pill')
 quick.id='amend-current'
 toolbar.append(notice,quick)
 form.before(toolbar,receiptNote)
 const more = btn('',menu,'')
 more.title='历史与账户'; more.append(svg('list')); more.type='button'
 $('#mic').before(more)
 const attach=btn('＋',()=>post('attach'),'')
 attach.type='button'
 attach.id='attach'
 attach.title='添加图片、PDF、Word、Excel 或文本'
 attach.setAttribute('aria-label',attach.title)
 more.before(attach)
 const tray=el('div','attachments')
 message.before(tray)
 let files=[],reading=false
 function showFiles(){
   tray.replaceChildren()
   updateButtons()
   if(reading)tray.append(el('small','','正在读取附件…'))
   if(files.length)tray.append(el('small','','发送后交给当前模型分析 · 点击文件移除'))
   files.forEach((name,i)=>{
     const b=btn(name+' ×',()=>post('removeFile',i),'pill')
     b.type='button';b.disabled=reading||!!current?.sending;tray.append(b)
   })
 }
 const originalShow=show, originalChoose=choose, originalRefresh=refresh, originalOpen=openPage
 let current, first=true, lastTurn='', pending=null
 function updateButtons(){
   const busy=!!current?.busy
   const blocked=reading||!!pending||!!current?.sending
   for(const button of tray.querySelectorAll('button'))button.disabled=blocked
   attach.disabled=blocked
   quick.hidden=!current?.plan.amendable||!!files.length||reading
   quick.disabled=blocked
   $('#send').disabled=blocked
   $('#send').title=busy?'加入下一项任务':'发送 · Enter，换行 · Shift + Enter'
   $('#send').setAttribute('aria-label',$('#send').title)
   message.placeholder=busy?'Enter 排队，点上方按钮补充当前任务':'输入要求，Shift + Enter 换行'
   if(busy&&quick.hidden)message.placeholder='输入下一项任务…'
 }
 function amend(field,id){
   if(pending||current.sending)return
   const value=field.value
   if(!value.trim()){field.focus();return notify('先输入要补充的要求')}
   if(value.length>16000)return notify('请将要求缩短至 16000 字以内')
   pending={kind:'amended',field,value}
   updateButtons()
   post('amend',value,{task:id,extra:field!==message})
 }
 const activeTab=()=>all('section').findIndex(s=>!s.hidden)
 const setConfig=values=>post('save',values)
 function nav(i){
   originalShow(i)
   post('tab',tabs[i])
   if(i===0){fitMessage();message.focus()}
 }
 all('nav button').forEach((b,i)=>b.onclick=()=>nav(i))
 $('#drag').onpointerdown=e=>{if(!e.target.closest('button')&&e.button===0)bridge.postMessage('drag')}
 function foldPanel(){
   post('fold',message.value)
 }
 $('#fold').onclick=foldPanel
 document.onkeydown=e=>{
   if(e.key!=='Escape'||pop.open||e.isComposing)return
   if(current.busy)stopTask()
   else if(activeTab()===2&&page>=0)rootSettings()
   else foldPanel()
 }
 $('#provider').onclick=()=>{nav(2);openPage(0)}
 $('#voice').onclick=$('#mic').onclick=()=>post('voice')
 function stopTask(){post('stop',null,{task:current.plan.task_id||''})}
 $('#reset').onclick=()=>{if(current.busy)stopTask();else if(!pending&&!current.sending){message.value='';fitMessage();post('reset')}}
 const prompts=['框选翻译第一段','整理下载文件夹，先列出计划','总结当前网页的主要内容']
 all('#ideas button').forEach((b,i)=>b.onclick=()=>{message.value+=(message.value?' ':'')+prompts[i];fitMessage();message.focus()})
 $('form').onsubmit=e=>{
   e.preventDefault()
   if(pending||current.sending||reading||(!message.value.trim()&&!files.length))return
   if(files.length&&current.busy)return notify('请等当前任务完成后再发送附件')
   if(files.length&&!message.value.trim())message.value='请分析附件'
   if(message.value.length>16000)return notify('请将要求缩短至 16000 字以内')
   pending={kind:'submitted',field:message,value:message.value}
   updateButtons()
   post('submit',message.value,{queued:current.busy})
 }
 notice.onclick=()=>nav(1)
 function menu(){
   const add=popup('历史与账户')
   add(btn('查看对话历史',()=>post('history'),'row'))
   add(btn('查看账户用量',()=>{post('usage');usage()},'row'))
 }
 function usage(){
   const add=popup('账户用量')
   pop.dataset.usage='yes'
   const values=current.usage||['—','—','—']
   ;['账户余额','本机今日请求','本机今日 Token'].forEach((label,i)=>add(row(label,el('span','mint',values[i]))))
 }
 pop.addEventListener('close',()=>delete pop.dataset.usage)
 function timingRows(add,t){
   const seconds=ms=>ms<1000?Math.round(ms)+' ms':(ms/1000).toFixed(2)+' 秒'
   const routes={local:'本地指令',direct:'直接执行',preflight:'检查环境',interpret:'理解目标',escalate:'升级',
     milestones:'里程碑规划',replan:'重新规划',idle_review:'空闲核验',clarify:'等待补充',
     cancel:'取消',skill:'技能',attachment:'附件分析',delivery:'合并验收',short_edit:'连续编辑',
     single_scroll:'单次滚动',resume_direct:'继续执行',text_only:'仅回答',backtrack:'返回上个界面',
     initial_navigation:'打开指定网页',edit_recheck:'重新确认输入目标',verified_navigation:'核对控件',
     detour:'发现偏航',restored:'恢复操作',back_after_esc:'再次返回',navigation_guard:'核对返回位置',
     local_correction:'局部纠错',quick_check:'快速核验',parallel_retry:'重试超时项',progress_extension:'继续导航',
     target_recheck:'重新定位目标',invalid_pointer:'拦截无效坐标',
     repeat_guard:'阻止重复操作',progress_guard:'核对进度',draft_guard:'保留草稿'}
   add(row(t.phases?.queue?'前台耗时（含排队）':'本轮前台耗时',el('span','mint',seconds(t.elapsed_ms))))
   const level={L0:'本地指令',L1:'简单操作',L2:'单目标多步',L3:'复杂任务'}[t.level]
   if(level)add(row(level,t.review==='always'?'严格核验':'按需核验'))
   add(el('small','',(t.routes||[]).map(k=>routes[k]||k).join(' → ')))
   if(t.first_response_ms!=null)add(row('首次回复或操作反馈',seconds(t.first_response_ms)))
   if(t.voice_to_response_ms!=null)add(row('语音分句结束到首次反馈',seconds(t.voice_to_response_ms)))
   if(t.first_action_ms!=null)add(row('首个操作等待',seconds(t.first_action_ms)))
   if(t.delivery?.attempts)add(row('交付核验 · '+t.delivery.attempts+' 次',t.delivery.passed?'通过':'未通过'))
   if(t.recovery_attempts){
     const times=t.recovery_ms||[]
     add(row('偏航后恢复操作',times.length+' / '+t.recovery_attempts+' 次'))
     if(times.length)add(row('恢复用时',times.map(seconds).join('、')))
   }
   const phases={queue:'排队等待',asr:'语音识别（另计）',routing:'任务分流',setup:'准备上下文',recall:'记忆检索',
     interpret:'需求理解',planner_model:'规划模型',action_model:'执行模型',observe:'画面变化',
     refresh:'等待新画面',parallel_checks:'并行核验',verification:'文件检查',
     discovery:'检查模型与工具',edit_probe:'核对输入框',
     capture:'截取画面',action:'桌面操作',settle:'等待界面更新',skill:'技能调用',
     permission:'等待授权',reflection:'结果核验',delivery_review:'交付核验'}
   for(const [k,label] of Object.entries(phases)){
     const p=t.phases?.[k]
     if(p)add(row(label+' · '+p.count+' 次',seconds(p.ms)))
   }
   add(el('small','','从最近一次请求或改口开始计时。部分阶段并行，耗时不能直接相加。'))
 }
 function history(rows){
   const add=popup('对话历史')
   if(!rows.length)add(el('p','','还没有对话记录'))
   for(const t of rows.reverse()){
     const b=btn('',()=>{
       const showRow=popup(t.stamp+'  '+t.result)
       showRow(el('p','me',t.prompt))
       showRow(el('p','',[...t.replies,t.detail].filter(Boolean).join('\n')))
       if(t.timing)timingRows(showRow,t.timing)
       showRow(btn('填入对话框',()=>{pop.close();nav(0);message.value=t.prompt;fitMessage()},'pill primary'))
     },'row')
     b.append(el('span','',t.prompt.slice(0,65)),el('small','',t.stamp));add(b)
   }
 }
 // Only the small timer node ticks. Plan updates must not reset the composer or its IME state.
 const activity=el('div','activity'), stream=el('p','stream')
 activity.id='activity'
 activity.setAttribute('aria-label','当前任务')
 log.before(activity)
 let start=0, activityKey=''
 function tickClock(){
   if(!current?.busy||first)return
   const s=Math.max(0,Math.floor((performance.now()-start)/1000))
   const clock=[Math.floor(s/60),s%60].map(n=>String(n).padStart(2,'0')).join(':')
   for(const timer of document.querySelectorAll('.task-clock'))timer.textContent=clock
 }
 setInterval(tickClock,1000)
 function actions(p){
   const id=p.task_id, line=el('div','task-actions')
   if(p.canPause)line.append(btn(p.paused?'继续':'暂停',()=>post('pause',!p.paused,{task:id})))
   if(p.canTakeover)line.append(btn('我来操作',()=>post('takeover',null,{task:id})))
   line.append(btn('停止',()=>post('stop',null,{task:id||''}),'pill warn'))
   return line
 }
 function restoreButton(job){
   const label=job.id===current.confirm?'已核对，确认恢复':job.reason==='已交给你操作'?'交还 AI':'继续执行'
   const revision=current.clearToken
   return btn(label,()=>post('resume',job.id,{revision}),'pill primary')
 }
 function activityCard(v){
   const p=v.plan, g=p.progress
   const handoff=!v.busy&&v.saved.find(j=>j.reason==='已交给你操作')
   const key=JSON.stringify([v.busy,p.task_id,v.phase,g,p.canPause,p.canTakeover,p.paused,p.pending,handoff,v.confirm])
   if(activityKey===key)return
   activityKey=key
   activity.replaceChildren()
   activity.hidden=!v.busy&&!handoff
   if(activity.hidden)return
   activity.classList.toggle('consent',p.pending)
   const head=btn('',()=>nav(1),'task-head')
   const phase=el('span','',handoff?'已交给你操作':v.phase||'正在处理…')
   phase.setAttribute('role','status')
   head.append(phase,el('small',handoff?'':'task-clock'),svg('right'))
   activity.append(head)
   if(handoff){
     activity.append(el('small','current-step',handoff.goal))
     activity.append(handoff.inflight?btn('核对上次操作',()=>nav(1)):restoreButton(handoff))
   }else{
     if(g.total){
       if(g.step)activity.append(el('small','current-step',g.step))
       const bar=el('progress');bar.max=g.total;bar.value=g.done.length
       bar.setAttribute('aria-label','已完成步骤')
       activity.append(bar)
     }
     activity.append(actions(p))
   }
 }
 function conversation(){
   const v=current
   activityCard(v)
   receiptNote.textContent=v.receiptNote||''
   const key=JSON.stringify([v.turns,v.notice,v.candidates,v.busy])
   const stick=log.hidden || log.scrollHeight-log.scrollTop-log.clientHeight < 50
   const changed=key!==lastTurn||stream.textContent!==v.stream
   if(key!==lastTurn){
     lastTurn=key
     log.replaceChildren()
     for(const t of v.turns){
       log.append(el('p','me',t.prompt))
       if(t.actions.length)log.append(el('small','',t.actions.join(' → ')))
       const picking=t===v.turns.at(-1)&&t.result==='选择文件'&&v.candidates?.choices?.length
       for(const line of t.replies)log.append(el('p','',picking?line.split('\n')[0]:line))
       if(t.result&&!picking)log.append(el('small',t.result==='已完成'?'mint':'result',t.result))
       if(t.detail&&t.detail!==t.replies.at(-1)&&t.detail!=='操作已完成。')log.append(el('p','',t.detail))
     }
     if(v.notice)log.append(el('p','mint',v.notice))
     if(!v.busy && v.candidates?.choices?.length){
       const choices=el('div','target-choices')
       const pick=index=>post('pickTarget',index,{token:v.candidates.token})
       v.candidates.choices.forEach((label,i)=>{
         const item=btn('',()=>pick(i+1),'target-choice')
         item.append(el('b','',String(i+1)),el('span','',label))
         choices.append(item)
       })
       choices.append(btn('取消选择',()=>pick(0),'pill'))
       log.append(choices)
     }
     $('#intro').hidden=!!log.childElementCount
     log.hidden=!$('#intro').hidden
   }
   if(changed){
     stream.textContent=v.stream
     if(v.stream)log.append(stream)
     else stream.remove()
     if(stick)requestAnimationFrame(()=>log.scrollTop=log.scrollHeight)
   }
   listening=v.hearing
   $('#mic').classList.toggle('mint',v.live||v.standby)
   $('#mic').replaceChildren(...(v.live||v.standby ? ['关麦'] : [svg('mic')]))
   $('#voice').title=$('#mic').title=v.live||v.standby?'彻底关麦':'开启语音'
   $('#greet').textContent=v.hearing?'正在聆听…':'今天想做点什么？'
   $('#hint').textContent=v.preview?'离线预览 · 不会实际操作电脑':!v.ready?'正在连接本机服务…':v.live?'语音已开启，点击光球关麦':v.standby?'正在等待唤醒词，点击光球关麦':'告诉我你的想法，或直接交给我操作'
   $('#reset').innerHTML=v.busy?'<svg viewBox="0 0 24 24"><rect x="5" y="5" width="14" height="14" rx="3"/></svg>':icon('plus')
   $('#reset').classList.toggle('running',v.busy)
   $('#reset').title=v.busy?'停止任务':'清空当前视图，保留历史'
   updateButtons()
   const total=v.plan.progress.total
   const progress=total?'进度 '+v.plan.progress.done.length+'/'+total:'查看任务进度'
   const queue=v.queued.length?'排队 '+v.queued.length:''
   const badge=v.plan.pending?'任务等待授权':v.busy?[progress,queue].filter(Boolean).join(' · '):
     [queue,v.saved.length?v.saved.length+' 项待恢复':''].filter(Boolean).join(' · ')
   notice.textContent=badge
   all('nav button')[1].classList.toggle('dot',!!badge)
   all('nav button')[2].classList.toggle('dot',!!v.newVersion)
 }
 // Task and permission controls always refer to the snapshot that drew them.
 const extra=$('#extra')
 let taskKey=''
 render=()=>{
   if(!current)return
   const v=current, p=v.plan, id=p.task_id
   const key=JSON.stringify([p,v.generation,v.busy,v.shelf,v.queued,v.saved,v.clearToken,v.clearing,v.confirm,v.phase,v.receiptNote,p.goal||v.turns.at(-1)?.prompt])
   if(taskKey===key)return
   taskKey=key
   const y=task.scrollTop
   // Retain the input node across progress events so IME composition survives.
   const keepInput=p.amendable&&extra.isConnected&&extra.dataset.task===String(id)
   const composer=keepInput?extra.parentElement:null
   for(const child of Array.from(task.children))if(child!==composer)child.remove()
   const summary=el('div')
   task.prepend(summary)
   if(v.shelf)summary.append(el('p','mint',v.shelf))
   if(v.receiptNote)summary.append(el('small','receipt-note',v.receiptNote))
   if(v.busy||p.goal){
     const list=p.steps||[],graph=p.progress,done=graph.done.length
     const header=row(v.phase,el('small','mint',list.length?done+' / '+list.length:''))
     if(v.busy)header.append(el('small','task-clock'))
     summary.append(header)
     if(v.busy)summary.append(actions(p))
     summary.append(el('h2','',p.goal||v.turns.at(-1)?.prompt||'当前任务'))
     if(p.acceptance)summary.append(el('p','mint','验收要求 · '+p.acceptance))
     if(p.receipt)summary.append(el('p','mint','文件核验通过 · '+p.receipt))
     if(p.guides?.length)summary.append(el('small','mint','参考技能 · '+p.guides.join('、')))
     if(p.screenshots)summary.append(el('small','','已登记网页截图 '+p.screenshots+' 张'))
     if(v.busy&&p.pending){
       const answer=allow=>post('permission',allow,{task:id,generation:v.generation})
       summary.append(el('p','',p.permission||'操作需要确认'),el('small','mint',p.answering?'正在等待确认…':p.voice||'请确认本次操作'))
       if(!p.answering)summary.append(row(btn('拒绝',()=>answer(false)),btn('仅允许本次',()=>answer(true),'pill primary')))
     }
     if(list.length){
       const bar=el('progress');bar.max=list.length;bar.value=done
       const ol=el('ol');ol.id='steps'
       list.forEach((s,i)=>{
         const complete=graph.done.includes(i)
         const ready=v.busy&&graph.ready.includes(i)
         const li=el('li',ready?'mint':'')
         li.append(complete?svg('check'):ready?svg('star'):String(i+1),s)
         ol.append(li)
       })
       summary.append(bar,ol)
     }
     for(const change of p.updates||[])summary.append(el('p','mint','补充 · '+change))
     if(p.amendable){
       if(!keepInput){
         extra.dataset.task=String(id)
         extra.onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing&&!e.repeat)amend(extra,id)}
         task.append(row(extra,btn('补充要求',()=>amend(extra,id))))
       }
       if(list.length)task.append(btn('暂存任务',()=>post('checkpoint',null,{task:id})))
     }
   }
   for(const [title,rows] of [['排队中',v.queued],['待恢复',v.saved]]){
     if(!rows.length)continue
     if(rows===v.saved&&v.clearToken){
       const bar=el('div','saved-heading')
       const clear=btn(v.clearing?'正在清除…':'一键清除',()=>{
         clear.disabled=true
         post('clearSaved',v.clearToken)
         // A repeated send error can leave the host snapshot unchanged.
         setTimeout(()=>{if(clear.isConnected&&!current.clearing)clear.disabled=false},1000)
       })
       clear.disabled=v.clearing
       clear.title='仅删除待恢复任务，不影响运行中和排队中的任务。清除后无法恢复。'
       clear.setAttribute('aria-label','清除全部 '+rows.length+' 项待恢复任务')
       bar.append(el('h2','',title+' · '+rows.length),clear)
       task.append(bar)
     }else task.append(el('h2','',title))
     for(const job of rows){
       task.append(el('p','',job.goal))
       if(job.reason)task.append(el('small','',job.reason))
       if(job.review?.length){
         const history=el('details','')
         history.append(el('summary','','查看执行记录'))
         for(const line of job.review)history.append(el('p','',line))
         task.append(history)
       }
       if(job.inflight)task.append(el('p','mint','请先核对上次操作 · '+job.inflight))
       const controls=row(btn('移除',()=>confirmAction('移除任务',job.goal,()=>post('discard',job.id,{revision:v.clearToken}))))
       if(rows===v.saved&&!v.busy)controls.append(restoreButton(job))
       task.append(controls)
     }
   }
   if(!summary.childElementCount&&task.childElementCount===1)task.append(el('h2','','暂无任务'),el('p','','在对话中提交任务后，可以在这里查看进度和补充要求。'))
   task.append(btn('返回对话',()=>nav(0),'row'))
   task.scrollTop=p.pending?0:y
 }
 refresh=()=>{
   originalRefresh()
   if(!current)return
   const c=current.config
   const provider=c.dialect==='deepseek'?(/^https:\/\/api\.deepseek\.com(\/|$)/i.test(c.url)?'DeepSeek':'视觉 HTTP'):c.dialect==='gemini_live'?'Gemini':'OpenAI'
   const mini=c.minicpm_enabled==='1'
   const voice=mini?(c.minicpm_background==='1'?'双模型':'MiniCPM-o'):provider
   $('#provider').replaceChildren(voice,svg('down'))
   const summaries=all('.pref small')
   summaries[0].textContent=mini?'MiniCPM-o 5.5'+(c.minicpm_background==='1'?' + '+provider:''):c.model
   summaries[4].textContent=current.preview?'模拟开关':current.skills.length?current.skills.filter(s=>s.enabled).length+' 项已启用':'管理技能'
   summaries[5].textContent='历史与恢复'
   summaries[8].textContent=current.preview?'离线预览':current.version||'本地开发版'
 }
 choose=i=>{post('mode',modesById[i]);originalChoose(i)}
 openPage=i=>{
   originalOpen(i)
   $('#heading small').textContent=current.preview?'仅本次预览有效':current.saving?'正在保存…':''
   if(i===4&&!current.preview)post('skills')
 }
 function password(label,storage='本机明文保存'){
   const n=field(current.preview?'预览请勿填写真实密钥':label+' · 留空沿用，'+storage,'')
   n.type='password';n.readOnly=current.preview;n.autocomplete='new-password'
   return n
 }
 function saveButton(get){
   detail.append(btn('保存并应用',()=>{
     if(current.saving)return
     const data=get()
     if(data)setConfig(data)
   },'row primary'))
 }
 screens[0]=()=>{
   const c=current.config
   const draft={voice:c.minicpm_enabled==='1'?1:c.dialect==='openai_realtime'?2:c.dialect==='gemini_live'?3:0,
     background:c.minicpm_background==='1', think:['auto','on','off'].indexOf(c.thinking_mode),
     region:+(c.minicpm_region==='global'),screen:c.minicpm_screen==='1',vision:+(c.vision_enabled==='1')}
   const defaults=[['https://api.deepseek.com','deepseek-flash'],
     ['wss://api.openai.com/v1/realtime','gpt-4o-realtime-preview'],
     ['wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent','gemini-2.0-flash-live-001']]
   let dialect=Math.max(0,voices.indexOf(c.dialect))
   segment('语音 · 对话方式',['本地识别','MiniCPM-o','OpenAI','Gemini'],draft,'voice',()=>{
     const next=Math.max(0,draft.voice-1)
     if(next!==dialect){
       dialect=next
       ;[url.value,model.value]=voices[next]===c.dialect?[c.url,c.model]:defaults[next]
       key.value=''
     }
     update()
   })
   const info=el('p')
   detail.append(info)
   segment('ModelBest 服务区',['国内','国际'],draft,'region',()=>{miniKey.value=''})
   const miniKey=password('MiniCPM-o 5.5 密钥','Windows 加密保存')
   const upload=field('本次连接上传限额 · MiB（1–1024）',c.minicpm_upload_mib||'128')
   Object.assign(upload,{id:'mini-upload',type:'number',min:'1',max:'1024',step:'1',required:true})
   detail.append(el('p','','重新开麦不重置。仅限 MiniCPM 实时上传，不是费用上限。'))
   const speaker={on:current.miniSpeaker!==false}
   toggle('MiniCPM-o 语音播报',speaker,'on',()=>post('miniSpeaker',speaker.on))
   detail.append(el('p','','立即生效。关闭后仍可说话、看字幕和执行任务。'))
   toggle('语音会话允许看屏',draft,'screen',update)
   const miniNodes=[...detail.children].slice([...detail.children].indexOf(info)+1)
   segment('视觉 · 画面理解',['共用模型','独立 API'],draft,'vision',update)
   const visionSwitch=detail.lastChild
   const note=el('p')
   detail.append(note)
   const visualUrl=field('视觉地址 · OpenAI 兼容',c.vision_url||'')
   visualUrl.placeholder='https://example.com/v1'
   const visualModel=field('视觉模型 ID',c.vision_model||'')
   const visualKey=password('视觉密钥','Windows 加密保存')
   const http=el('h2')
   detail.append(http)
   toggle('复杂语音任务交给推理模型',draft,'background',update)
   const delegate=detail.lastChild
   const desc=el('p')
   detail.append(desc)
   const url=field('接口地址',c.url), model=field('模型名称 / ID',c.model),key=password('API Key')
   model.id='task-model'
   visualModel.id='vision-model'
   visualUrl.id='vision-url'
   segment('思考模式',['自动','开启','关闭'],draft,'think')
   const think=detail.lastChild
   function update(){
     const mini=draft.voice===1, realtime=dialect>0, independent=draft.vision&&!realtime
     miniNodes.forEach(n=>n.hidden=!mini)
     info.textContent=mini?'开麦或唤醒后，语音发送至 ModelBest。云端可能计费。':
       realtime?'实时会话共用同一服务处理语音和画面。':'保留现有语音识别设置，支持本地唤醒和常用指令。'
     visionSwitch.hidden=visionSwitch.previousSibling.hidden=note.hidden=realtime
     note.textContent=independent?'含图请求及其上下文交给独立视觉服务。'+(mini&&draft.screen?'语音按需发送主屏画面，识别结果回传 ModelBest。':''):
       (mini&&draft.screen?'开麦时每秒向 ModelBest 发送一帧主屏画面，可能包含敏感内容。':'')+'文字和后台任务中的图片由推理模型处理。'
     for(const n of [visualUrl,visualModel,visualKey])n.parentNode.hidden=!independent
     delegate.hidden=!mini
     http.textContent=realtime?'实时服务':'推理 · 文字与任务'
     desc.hidden=!mini
     desc.textContent=draft.background?'请单独配置推理接口，用于规划和执行复杂任务。':'语音由 MiniCPM-o 独立处理，无需推理密钥。下方接口仅用于文字任务。'
     think.hidden=think.previousSibling.hidden=realtime
   }
   update()
   saveButton(()=>{
     const mini=draft.voice===1,independent=!dialect&&!!draft.vision
     if(mini&&!upload.reportValidity())return
     if(mini&&(c.device_target!=='windows'||c.asr_mode!=='local'))return notify('请先在语音与控制中选择 Windows 和本地识别')
     if(!url.value.trim()||!model.value.trim())return notify('请填写接口地址和模型名称')
     if(independent&&(!visualUrl.value.trim()||!visualModel.value.trim()))return notify('请填写视觉地址和模型名称')
     if(url.value.trim()!==c.url&&!key.value.trim()&&!current.preview)return notify('更换接口地址时请同时填写对应的新密钥')
     const data={dialect:voices[dialect],model:model.value.trim(),url:url.value.trim(),token:key.value,thinking_mode:['auto','on','off'][draft.think],
       minicpm_enabled:String(+mini),minicpm_background:String(+(mini&&draft.background)),
       ...(mini?{minicpm_upload_mib:String(upload.valueAsNumber)}:{}),
       minicpm_screen:String(+(mini&&draft.screen)),minicpm_region:draft.region?'global':'cn',
       vision_enabled:String(+independent),vision_url:visualUrl.value.trim(),vision_model:visualModel.value.trim(),
       vision_api_key:independent?visualKey.value:'',minicpm_api_key:mini?miniKey.value:''}
     key.value=miniKey.value=visualKey.value='';return data
   })
   detail.append(btn('账户用量',()=>{post('usage');usage()},'row'))
 }
 const voiceprintLabel=()=>current.voiceprintBound?'只听我的声音 · 已启用':'只听我的声音 · 绑定'
 const voiceprint=action=>post('voiceprint',action)
 function enrollment(info){
   const add=popup('只听我的声音')
   // Keyboard clicks have (0,0) coordinates and would trigger backdrop dismissal.
   const action=(label,value,cls='row')=>add(btn(label,e=>{
     e.stopPropagation()
     voiceprint(value)
   },cls))
   pop.dataset.enrolling='yes'
   add(el('small','mint',info.title))
   add(el('p','',info.phrase))
   add(el('p','mint',info.message))
   if(!info.busy){
     if(info.ready){
       action('试说验证','test','row primary')
       action('重新录入','record')
       action(info.confirm?'确认删除':'删除声纹',info.confirm?'confirm':'delete','row warn')
     }else action(info.record,'record','row primary')
   }
   add(el('p','','语音指令已暂停。仅在本机比对，保存加密声纹，不保存录音。回放或多人同时说话可能误触发。'))
   pop.lastChild.textContent=info.busy?'取消并返回':'返回'
 }
 pop.addEventListener('close',()=>{
   if(pop.dataset.enrolling){
     delete pop.dataset.enrolling
     voiceprint('back')
   }
 })
 function dictionary(data){
   if(data.message)notify(data.message)
   if(!data.items||activeTab()!==2||page!==2)return
   const add=popup('个人词典')
   const submit=value=>post('dictionary',value)
   const entries=Object.entries(data.items)
   const hint=data.persistent?'仅保存在这台电脑上':'记忆已关闭，别名仅在本次连接有效'
   add(el('small','mint',hint))
   const edit=(name='',target='')=>{
     const append=popup(name?'修改别名':'添加别名')
     const field=(title,value,max)=>{
       const node=el('input')
       node.value=value
       node.maxLength=max
       node.placeholder=title
       node.setAttribute('aria-label',title)
       node.autocomplete='off'
       append(node)
       return node
     }
     const alias=field('简称，例如小绿',name,32)
     alias.readOnly=!!name
     const value=field('应用名或文档完整路径',target,512)
     append(el('small','','可以填微信、飞书等内置应用，或桌面、文档、下载目录中的普通文档。'))
     append(btn('保存',()=>{
       if(!alias.value.trim()||!value.value.trim())return notify('请填写简称和目标')
       submit({op:'set',alias:alias.value.trim(),target:value.value.trim()})
     },'row primary'))
     if(name)append(btn('删除这个别名',()=>confirmAction('移除“'+name+'”','保留原文件和应用。',()=>{
       submit({op:'remove',alias:name})
     }),'row warn'))
     ;(name?value:alias).focus()
   }
   add(btn('＋ 添加别名',()=>edit(),'row primary'))
   if(!entries.length)add(el('p','','也可以先打开文件，再说“以后叫它周报”。'))
   for(const [name,target] of entries){
     const item=btn('',()=>edit(name,target),'row alias-item')
     const label=el('span','',name)
     label.append(el('small','',target))
     item.append(label,svg('right'))
     add(item)
   }
   pop.lastChild.textContent='返回'
 }
 screens[2]=()=>{
   const d={...state}
   segment('语音识别',['本地识别','远程接口'],d,'asr',update)
   const key=password('远程识别密钥')
   toggle('唤醒词「你好，奶龙」',d,'wake')
   const wake=detail.lastChild
   function update(){key.parentNode.hidden=!d.asr;wake.hidden=!!d.asr||current.config.dialect!=='deepseek'}
   update()
   if(current.voiceprintBound!=null){
     const bind=btn(voiceprintLabel(),()=>voiceprint('open'),'row')
     bind.id='voiceprint'
     detail.append(bind)
   }
   segment('控制目标',['Windows','安卓 ADB'],d,'target')
   toggle('虚拟光标',d,'cursor')
   if(!current.preview)detail.append(btn('个人词典 · 应用和文件简称',()=>post('dictionary',{op:'list'}),'row'))
   saveButton(()=>{
     if(current.config.minicpm_enabled==='1'&&(d.target||d.asr))return notify('切换识别或控制目标前，请先在模型配置中关闭 MiniCPM-o')
     const data={asr_mode:d.asr?'http':'local',asr_api_key:key.value,wake_word:+d.wake+'',device_target:d.target?'android':'windows',virtual_cursor:+d.cursor+''}
     key.value='';return data
   })
 }
 screens[3]=()=>{
   const d={...state}
   range('截图长边',d,'edge',640,3840,' px')
   range('JPEG 质量',d,'quality',30,95,'%')
   saveButton(()=>({capture_max_edge:String(d.edge),capture_jpeg_quality:String(d.quality)}))
 }
 screens[4]=()=>{
   if(current.preview){
     skills.forEach(s=>toggle(s.name,s,'enabled'))
     detail.append(el('small','','仅模拟开关，不安装或调用技能。'));return
   }
   detail.append(row(btn('模板',()=>post('directory','examples')),btn('技能目录',()=>post('directory')),btn('刷新',()=>post('skills'))))
   detail.append(el('p','','启用后可自动调用，首次使用可能下载组件。技能可使用当前用户的文件、网络和设备权限，请只启用可信来源。'))
   if(current.installing)detail.append(el('p','mint','正在安装 · '+current.installing))
   for(const guide of [true,false]){
     const items=current.skills.filter(s=>s.id.startsWith('guide:')===guide)
     detail.append(el('h2','',guide?'规划技能':'MCP 工具'))
     if(!guide)detail.append(btn('＋ 添加 MCP 服务',()=>{
       const add=popup('添加本地 MCP 服务')
       add(el('p','','发送安装指令后将直接从 PyPI 下载并运行指定版本和依赖，请核对包名和来源。'))
       const pkg=el('input')
       pkg.placeholder='包名==版本号'
       add(pkg)
       const prepare=text=>{
         if(current.busy||files.length||message.value.trim())return notify('请先完成当前任务或处理对话草稿')
         pop.close();nav(0);message.value=text;message.focus()
       }
       add(btn('填入安装指令',()=>{
         if(!/^[a-z][a-z0-9-]{1,55}==\d+(?:\.\d+){1,3}$/.test(pkg.value.trim()))return notify('请填写包名和固定版本号')
         prepare('安装 MCP '+pkg.value.trim())
       },'row'))
       add(btn('填入 Excel MCP 安装指令',()=>prepare('安装 Excel MCP'),'row'))
     },'row'))
     if(guide)detail.append(el('small','','成功的多步任务可生成本地草稿。请在技能目录审阅后启用，选中时才将正文交给模型。'))
     for(const s of items){
       const b=btn('',()=>post('skill',s.id),'row skill-item')
       b.dataset.skill=s.id
       const label=el('span','',s.name);label.append(el('small','',s.desc))
       b.append(svg(guide?'star':'grid'),label,el('small',s.enabled?'mint':'',s.enabled?'停用':'启用'));detail.append(b)
       if(s.draft)detail.append(btn('审阅本地草稿',()=>post('reviewDraft',{id:s.id,digest:s.draft}),'pill'))
       if(s.enabled&&s.canCheck){
         const [status,names]=current.mcpStatus[s.id]||['',[]]
         const test=btn(current.checkingMcp===s.id?'检测中…':'测试连接',()=>post('checkMcp',s.id))
         test.disabled=!!current.checkingMcp
         const line=row(test,el('small',names.length?'mint':'',status))
         if(names.length)line.append(btn('清单',()=>{
           const add=popup(s.name)
           names.forEach(name=>add(el('p','',name)))
         }))
         detail.append(line)
       }
     }
   }
   for(const error of current.errors)detail.append(el('p','warn',error))
 }
 screens[5]=()=>{
   detail.append(btn('对话历史',()=>post('history'),'row'),btn('管理待恢复任务',()=>nav(1),'row'))
   detail.append(el('p','','未完成任务最多保留 7 天，恢复执行前需要确认。'))
   if(!current.busy)detail.append(btn('清空本次对话列表',()=>confirmAction('清空本次对话列表','不会删除后台记忆和待恢复任务。',()=>post('clear')),'row warn'))
 }
 screens[6]=()=>{
   if(!current.preview){
     picker('桌面角色',pets,state.pet,i=>post('pet',skins[i]))
     picker('键盘配列',['65%','98 键','108 键','MacBook'],state.keyboard,i=>post('keyboard',keyboard[i]))
   }else detail.append(el('small','','预览模式不启动桌宠进程。'))
   segment('主题色',['极光青','冰川蓝','星云紫'],state,'tint',()=>{applyStyle();post('style',{tint:state.tint,opacity:state.opacity})})
   range('面板不透明度',state,'opacity',48,100,'%',applyStyle)
   $('#detail input[type=range]').onchange=()=>post('style',{tint:state.tint,opacity:state.opacity})
   toggle('流体动效',state,'motion',()=>post('motion',state.motion))
 }
 function applyStyle(){
   document.documentElement.style.setProperty('--mint',['#96ffe5','#9cdcff','#d5b8ff'][state.tint])
   $('#orb').style.filter='hue-rotate('+[0,40,105][state.tint]+'deg)'
   panel.style.setProperty('--glass',state.opacity+'%')
 }
 function updateControls(){
   if(current.preview)return
   detail.append(el('p','mint',current.update||''))
   detail.append(btn(current.checking?'检查或下载中…':'检查更新',()=>post('check'),'row'))
   const action=current.downloaded?(current.installable?'安装并重启':'打开下载目录'):(current.installable?'下载并重启 ':'下载更新 ')+current.newVersion
   if(current.newVersion&&!current.checking)detail.append(btn(action,()=>post('update'),'row primary'))
 }
 const reasoningOptions=screens[1]
 screens[1]=()=>{
   reasoningOptions()
   const options=['default','smart','always'], selection={mode:Math.max(0,options.indexOf(current.review))}
   segment('自动模式 · 结果核验',['跟随配置','按需','严格'],selection,'mode',()=>post('review',options[selection.mode]))
   detail.append(el('p','','按需核验会把低风险操作留到空闲时确认。严格核验会在前台等待结果。下个任务生效。'))
   const help={on:current.onlineHelp}
   toggle('遇到困难时查阅官方帮助',help,'on',()=>post('onlineHelp',help.on))
   detail.append(el('p','','优先查本机指南，再用预设的软件名和功能词查官方帮助。启用独立浏览器后，还可通过必应查找公开资料。'))
 }
 screens[7]=()=>{
   toggle('完成提示音',state,'sound',()=>setConfig({sound:state.sound}))
   if(!current.preview){
     toggle('定时检查更新',state,'update',()=>setConfig({auto_update_check:+state.update+''}))
     updateControls()
     detail.append(btn('打开网页控制台',()=>post('console'),'row'))
     if(current.restart)detail.append(btn('以管理员身份重启',()=>post('restart'),'row'))
   }
   detail.append(btn(current.preview?'退出预览':'退出 Windive',()=>confirmAction('确认退出','将关闭本次客户端。',()=>post('exit')),'row warn'))
 }
 screens[8]=()=>{
   detail.append(el('h2','','Windive'),el('p','',current.preview?'Windows 离线预览':current.version||'本地开发版'))
   if(!current.preview)detail.append(btn('GitHub 项目主页',()=>post('repository'),'row'))
   updateControls()
 }
 function update(v,route){
   const old=current
   current=v
   if(first||old?.plan.task_id!==v.plan.task_id||!old?.busy)start=performance.now()-v.elapsed*1000
   if(old?.plan.task_id!==v.plan.task_id||!v.busy){
     if(extra.value&&pending?.field===extra&&!message.value){
       message.value=extra.value
       pending.field=message
       fitMessage()
     }
     extra.value=''
   }
   if(v.shelf&&v.shelf!==old?.shelf&&(v.busy||old?.clearing))notify(v.shelf)
   const c=v.config
   Object.assign(state,{asr:+(c.asr_mode==='http'),wake:c.wake_word==='1',target:+(c.device_target==='android'),cursor:c.virtual_cursor==='1',
      edge:Number(c.capture_max_edge),quality:Number(c.capture_jpeg_quality),sound:v.sound,update:c.auto_update_check==='1',
      motion:v.motion,pet:skins.indexOf(v.appearance),keyboard:keyboard.indexOf(v.keyboard),opacity:v.opacity,tint:v.tint})
   applyStyle()
   panel.classList.toggle('still',!v.motion)
   originalChoose(Math.max(0,modesById.indexOf(v.mode)))
   conversation()
   render()
   if(route){
     if(pop.open)pop.close()
     originalShow(Math.max(0,tabs.indexOf(route[0])))
     if(route[0]==='历史')post('history')
     if(route[0]==='设置'&&pages.includes(route[1]))openPage(pages.indexOf(route[1]))
   }else if(activeTab()===2&&[1,4,5,6,7,8].includes(page)){
     originalOpen(page)
     $('#heading small').textContent=v.preview?'仅本次预览有效':''
   }
   if(pop.open&&pop.dataset.usage&&JSON.stringify(old?.usage)!==JSON.stringify(v.usage))usage()
   if($('#voiceprint'))$('#voiceprint').textContent=voiceprintLabel()
   if(v.enrollment && (!old?.enrollment || (pop.open && JSON.stringify(old.enrollment)!==JSON.stringify(v.enrollment)))){
     enrollment(v.enrollment)
   }else if(!v.enrollment && pop.dataset.enrolling && pop.open)pop.close()
   if(activeTab()===2&&page>=0&&$('#heading small'))$('#heading small').textContent=v.preview?'仅本次预览有效':v.saving?'正在保存…':''
   if(v.tip&&old&&v.tip!==old.tip)notify(v.tip)
   if(first){
     first=false
     panel.classList.add('ready')
     bridge.postMessage('painted')
     if(activeTab()===0)message.focus()
   }
   tickClock()
 }
 bridge.addEventListener('message',({data})=>{
   if(data.fold)return foldPanel()
   if(data.park){
     if(pop.open)pop.close()
     $('#detail').replaceChildren()
     pop.replaceChildren()
     files=[]
     reading=false
     showFiles()
     first=true
     return
   }
   if(first&&data.state)message.value=data.draft||''
   if(data.files||typeof data.reading==='boolean'){
     if(data.files)files=data.files
     if(typeof data.reading==='boolean')reading=data.reading
     showFiles()
   }
   if(data.state)update(data.state,data.route)
   if(data.history)history(data.history)
   if(data.dictionary)dictionary(data.dictionary)
   if(data.message)notify(data.message)
   if(pending&&typeof data[pending.kind]==='boolean'){
     const {field,value,kind}=pending
     pending=null
     if(data[kind]&&field.value===value)field.value=''
     updateButtons()
     fitMessage()
   }
   if(data.route&&activeTab()===0)fitMessage()
 })
})()
