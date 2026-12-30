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
 const quick=btn('补充当前任务',()=>amend(message,current.plan.task_id),'pill')
 quick.id='amend-current'
 toolbar.append(notice,quick)
 form.before(toolbar)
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
     b.type='button';b.disabled=reading;tray.append(b)
   })
 }
 const originalShow=show, originalChoose=choose, originalRefresh=refresh, originalOpen=openPage
 let current, first=true, lastTurn='', pending=null
 function updateButtons(){
   const busy=!!current?.busy
   const blocked=reading||!!pending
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
   if(pending)return
   const value=field.value
   if(!value.trim()){field.focus();return notify('先输入要补充的要求')}
   if(value.length>16000)return notify('请将要求缩短至 16000 字以内')
   pending={kind:'amended',field,value}
   updateButtons()
   post('amend',value,{task:id})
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
   if(pending){pending.fold=true;return}
   post('fold',message.value)
 }
 $('#fold').onclick=foldPanel
 document.onkeydown=e=>{
   if(e.key!=='Escape'||pop.open||e.isComposing)return
   if(current.busy)post('stop')
   else if(activeTab()===2&&page>=0)rootSettings()
   else foldPanel()
 }
 $('#provider').onclick=()=>{nav(2);openPage(0)}
 $('#voice').onclick=$('#mic').onclick=()=>post('voice')
 $('#reset').onclick=()=>{if(current.busy)post('stop');else if(!pending){message.value='';fitMessage();post('reset')}}
 const prompts=['框选翻译第一段','整理下载文件夹，先列出计划','总结当前网页的主要内容']
 all('#ideas button').forEach((b,i)=>b.onclick=()=>{message.value+=(message.value?' ':'')+prompts[i];fitMessage();message.focus()})
 $('form').onsubmit=e=>{
   e.preventDefault()
   if(pending||reading||(!message.value.trim()&&!files.length))return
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
 function conversation(){
   const v=current
   const key=JSON.stringify([v.turns,v.notice,v.phase])
   if(key!==lastTurn){
     lastTurn=key
     const stick=log.hidden || log.scrollHeight-log.scrollTop-log.clientHeight < 50
     log.replaceChildren()
     for(const t of v.turns){
       log.append(el('p','me',t.prompt))
       if(t.actions.length)log.append(el('small','',t.actions.join(' → ')))
       if(!t.result&&!t.replies.length)log.append(el('p','mint',v.phase||'正在处理…'))
       for(const line of t.replies)log.append(el('p','',line))
       if(t.detail)log.append(el('p','',t.detail))
     }
     if(v.notice)log.append(el('p','mint',v.notice))
     $('#intro').hidden=!!log.childElementCount
     log.hidden=!$('#intro').hidden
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
   const total=v.plan.steps?.length||0
   const progress=total?'进度 '+(v.plan.milestones?.done?.length??v.plan.completed??0)+'/'+total:'查看任务进度'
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
   const key=JSON.stringify([p,v.generation,v.busy,v.shelf,v.queued,v.saved,v.confirm,p.status||v.phase,p.goal||v.turns.at(-1)?.prompt])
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
   if(v.busy||p.goal){
     const list=p.steps||[],graph=p.milestones,done=graph?.done?.length??p.completed??0
     summary.append(row(p.status||v.phase,el('small','mint',list.length?done+' / '+list.length:'')))
     summary.append(el('h2','',p.goal||v.turns.at(-1)?.prompt||'当前任务'))
     if(p.acceptance)summary.append(el('p','mint','验收要求 · '+p.acceptance))
     if(p.receipt)summary.append(el('p','mint','文件核验通过 · '+p.receipt))
     if(p.guides?.length)summary.append(el('small','mint','参考技能 · '+p.guides.join('、')))
     if(p.screenshots)summary.append(el('small','','已登记网页截图 '+p.screenshots+' 张'))
     if(v.busy&&p.pending){
       const answer=allow=>post('permission',allow,{task:id,generation:v.generation})
       summary.append(el('p','',p.permission||'操作需要确认'),el('small','mint',p.voice||'请确认本次操作'),row(btn('拒绝',()=>answer(false)),btn('仅允许本次',()=>answer(true),'pill primary')))
     }
     if(list.length){
       const bar=el('progress');bar.max=list.length;bar.value=done
       const ol=el('ol');ol.id='steps'
       list.forEach((s,i)=>{
         const complete=graph?graph.done.includes(graph.ids[i]):i<done
         const ready=graph?graph.ready.includes(graph.ids[i]):i===done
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
       if(list.length)task.append(btn('暂存任务',()=>post('pause',null,{task:id})))
     }
   }
   for(const [title,rows] of [['排队中',v.queued],['待恢复',v.saved]]){
     if(rows.length)task.append(el('h2','',title))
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
       const controls=row(btn('移除',()=>confirmAction('移除任务',job.goal,()=>post('discard',job.id))))
       if(rows===v.saved&&!v.busy)controls.append(btn(job.id===v.confirm?'已核对，确认恢复':'继续执行',()=>post('resume',job.id),'pill primary'))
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
   $('#provider').replaceChildren(provider,svg('down'))
   const summaries=all('.pref small')
   summaries[0].textContent=c.model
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
 function password(label){
   const n=field(current.preview?'预览请勿填写真实密钥':label+' · 留空沿用，本机明文保存','')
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
   const c=current.config,draft={dialect:voices.indexOf(c.dialect),think:['auto','on','off'].indexOf(c.thinking_mode)}
   const defaults=[['https://api.deepseek.com','deepseek-flash'],
     ['wss://api.openai.com/v1/realtime','gpt-4o-realtime-preview'],
     ['wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent','gemini-2.0-flash-live-001']]
   segment('接口协议',['视觉 HTTP','OpenAI 实时','Gemini 实时'],draft,'dialect',()=>{
     ;[url.value,model.value]=defaults[draft.dialect]
     key.value=''
     think.hidden=thinkTitle.hidden=!!draft.dialect
   })
   const url=field('接口地址',c.url), model=field('模型名称 / ID',c.model),key=password('API Key')
   segment('思考模式',['自动','开启','关闭'],draft,'think')
   const think=detail.lastChild,thinkTitle=think.previousSibling
   think.hidden=thinkTitle.hidden=!!draft.dialect
   saveButton(()=>{
     if(!url.value.trim()||!model.value.trim())return notify('请填写接口地址和模型名称')
     if(url.value.trim()!==c.url&&!key.value.trim()&&!current.preview)return notify('更换接口地址时请同时填写对应的新密钥')
     const data={dialect:voices[draft.dialect],model:model.value.trim(),url:url.value.trim(),token:key.value,thinking_mode:['auto','on','off'][draft.think]}
     key.value='';return data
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
   saveButton(()=>{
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
   if(current.installing)detail.append(el('p','mint','正在安装 · '+current.installing))
   for(const guide of [true,false]){
     const items=current.skills.filter(s=>s.id.startsWith('guide:')===guide)
     detail.append(el('h2','',guide?'规划技能':'MCP 工具'))
     if(!guide)detail.append(btn('＋ 添加 MCP 服务',()=>{
       const add=popup('添加本地 MCP 服务')
       add(el('p','','通过对话安装 PyPI 的同名 stdio 服务。填写包名和固定版本，确认后才会下载并运行。'))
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
   detail.append(btn('切换到经典菜单',()=>post('classic'),'row'))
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
   if(old?.plan.task_id!==v.plan.task_id||!v.busy)extra.value=''
   if(v.shelf&&v.shelf!==old?.shelf&&v.busy)notify(v.shelf)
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
     pending=null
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
   if(data.message)notify(data.message)
   if(pending&&typeof data[pending.kind]==='boolean'){
     const {field,value,kind,fold}=pending
     pending=null
     if(data[kind]&&field.value===value)field.value=''
     updateButtons()
     fitMessage()
     if(fold)foldPanel()
   }
   if(data.route&&activeTab()===0)fitMessage()
 })
})()
