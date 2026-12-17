use super::*;

#[napi]
impl PixelMasterBridge {
    #[napi]
    pub fn set_progress_callback(&self, env: Env, callback: Option<JsFunction>) -> Result<()> {
        let callback = callback
            .map(|callback| {
                let mut function =
                    callback.create_threadsafe_function(0, |ctx| Ok(vec![ctx.value]))?;
                function.unref(&env)?;
                Ok::<_, Error>(function)
            })
            .transpose()?;
        *self
            .progress_callback
            .lock()
            .map_err(|_| napi_err("progress callback lock poisoned"))? = callback;
        Ok(())
    }

    #[napi]
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    #[napi]
    pub fn cancel_model_work(&self) {
        self.model_work_cancellation.cancel();
    }

    #[napi]
    pub fn reset_cancellation(&self) {
        self.cancel.reset();
    }

    #[napi]
    pub fn get_progress(&self) -> Option<ProgressDto> {
        self.progress.lock().ok().and_then(|g| g.clone())
    }

    #[napi]
    pub fn clear_progress(&self) {
        if let Ok(mut g) = self.progress.lock() {
            *g = None;
        }
    }

    #[napi]
    pub async fn close(&self) -> Result<bool> {
        self.model_work_cancellation.cancel();
        *self
            .progress_callback
            .lock()
            .map_err(|_| napi_err("progress callback lock poisoned"))? = None;
        self.with_session_read(|s| {
            s.close();
            Ok(true)
        })
        .await
    }
}
