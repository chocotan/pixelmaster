use std::{path::PathBuf,sync::Arc};
use gpui_kit::{div,Context,Entity,InteractiveElement,IntoElement,ParentElement,PathPromptOptions,Render,StatefulInteractiveElement,Styled,Window};
use crate::{bridge::RenderBridge,presets::{self,EditPreset},state::{EditorState,ProjectState},theme};

pub struct PresetPanel {
    editor:Entity<EditorState>,
    project:Entity<ProjectState>,
    bridge:Arc<RenderBridge>,
    entries:Vec<(PathBuf,EditPreset)>,
    error:Option<String>,
    expanded:bool,
}
impl PresetPanel {
    pub fn new(editor:Entity<EditorState>,project:Entity<ProjectState>,bridge:Arc<RenderBridge>) -> Self {
        let loaded=presets::list();
        let (entries,error)=match loaded { Ok(entries)=>(entries,None),Err(error)=>(Vec::new(),Some(format!("预设库：{error:#}"))) };
        Self { editor,project,bridge,entries,error,expanded:false }
    }
    fn reload(&mut self,cx:&mut Context<Self>) {
        match presets::list() { Ok(entries)=>{ self.entries=entries;self.error=None; },Err(error)=>self.error=Some(format!("预设库：{error:#}")) }
        cx.notify();
    }
    fn save(&mut self,cx:&mut Context<Self>) {
        let directory=presets::directory();
        if let Err(error)=std::fs::create_dir_all(&directory) { self.error=Some(format!("创建预设目录：{error:#}"));cx.notify();return; }
        let params=self.editor.read(cx).params;
        let curves=self.editor.read(cx).curves.clone();
        let receiver=cx.prompt_for_new_path(&directory,Some("我的预设.pmpreset"));
        cx.spawn(async move |view,cx| {
            let result=receiver.await;
            let _=view.update(cx,|panel,cx| match result {
                Ok(Ok(Some(mut path))) => {
                    path.set_extension("pmpreset");
                    let name=path.file_stem().and_then(|s| s.to_str()).unwrap_or("我的预设").to_owned();
                    let result=EditPreset::capture(name,params,curves).and_then(|preset| {
                        preset.save(&path)?;
                        if path.parent()!=Some(presets::directory().as_path()) {
                            let id=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
                            preset.save(&presets::directory().join(format!("saved-{id}.pmpreset")))?;
                        }
                        Ok(())
                    });
                    match result {
                        Ok(())=>{ panel.reload(cx);panel.expanded=true; },
                        Err(error)=>{ panel.error=Some(format!("保存预设失败：{error:#}"));cx.notify(); }
                    }
                }
                Ok(Ok(None))=>{},
                Err(error)=>{panel.error=Some(format!("保存对话框失败：{error}"));cx.notify();},
                Ok(Err(error))=>{panel.error=Some(format!("保存对话框失败：{error:#}"));cx.notify();},
            });
        }).detach();
    }
    fn import(&mut self,cx:&mut Context<Self>) {
        let receiver=cx.prompt_for_paths(PathPromptOptions { files:true,directories:false,multiple:false,prompt:Some("导入编辑预设".into()) });
        cx.spawn(async move |view,cx| {
            let result=receiver.await;
            let _=view.update(cx,|panel,cx| match result {
                Ok(Ok(Some(paths)))=>{
                    let result=(|| -> anyhow::Result<()> {
                        let source=paths.first().ok_or_else(|| anyhow::anyhow!("没有选择预设文件"))?;
                        let preset=EditPreset::load(source)?;
                        std::fs::create_dir_all(presets::directory())?;
                        let id=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
                        let target=presets::directory().join(format!("import-{id}.pmpreset"));
                        preset.save(&target)
                    })();
                    match result {
                        Ok(())=>{panel.reload(cx);panel.expanded=true;},
                        Err(error)=>{panel.error=Some(format!("导入预设失败：{error:#}"));cx.notify();}
                    }
                }
                Ok(Ok(None))=>{},
                Err(error)=>{panel.error=Some(format!("导入对话框失败：{error}"));cx.notify();},
                Ok(Err(error))=>{panel.error=Some(format!("导入对话框失败：{error:#}"));cx.notify();},
            });
        }).detach();
    }
    fn apply(&mut self,index:usize,cx:&mut Context<Self>) {
        let Some((_,preset))=self.entries.get(index).cloned() else { return; };
        let (params,curves)=match preset.apply(self.editor.read(cx).params) {
            Ok(result)=>result,
            Err(error)=>{self.error=Some(format!("应用预设失败：{error:#}"));cx.notify();return;}
        };
        let local_curves=self.editor.read(cx).local_curves.clone();
        if let Err(error)=self.bridge.restore_editor(params,&curves,&local_curves) {
            self.error=Some(format!("应用预设失败：{error:#}"));cx.notify();return;
        }
        self.editor.update(cx,|editor,cx| {editor.params=params;editor.curves=curves;cx.notify();});
        let editor=self.editor.clone();
        self.project.update(cx,|project,cx| {
            if let Some(index)=project.current {project.sync_from_editor_named(index,editor.read(cx),Some(&format!("预设 · {}",preset.name)));}
            cx.notify();
        });
        self.error=None;
        cx.notify();
    }
}
impl Render for PresetPanel {
    fn render(&mut self,_window:&mut Window,cx:&mut Context<Self>) -> impl IntoElement {
        div().p_2().flex_shrink_0().flex().flex_col().gap_1().text_sm()
            .border_b_1().border_color(theme::rgb(theme::HAIRLINE))
            .child(div().flex().justify_between().gap_2()
                .child(div().id("preset-list-toggle").cursor_pointer().child(if self.expanded {"▾ 用户预设"} else {"▸ 用户预设"})
                    .on_click(cx.listener(|panel,_,_,cx| {panel.expanded=!panel.expanded;panel.reload(cx);})))
                .child(div().id("preset-save").cursor_pointer().child("保存").on_click(cx.listener(|panel,_,_,cx| panel.save(cx))))
                .child(div().id("preset-import").cursor_pointer().child("导入").on_click(cx.listener(|panel,_,_,cx| panel.import(cx)))))
            .children(self.expanded.then(|| div().id("preset-list").max_h(gpui_kit::px(140.0)).overflow_y_scroll().flex().flex_col()
                .children(self.entries.iter().enumerate().map(|(index,(_,preset))| div().id(("preset-apply",index)).py_1().px_2()
                    .cursor_pointer().child(preset.name.clone()).on_click(cx.listener(move |panel,_,_,cx|panel.apply(index,cx)))))
                .children(self.entries.is_empty().then(||div().text_xs().text_color(theme::rgb(theme::TEXT_SECONDARY)).child("保存当前编辑或导入 .pmpreset")))))
            .children(self.error.iter().map(|error|div().text_xs().child(error.clone())))
    }
}
