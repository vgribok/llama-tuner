//! Keeps the computer from sleeping while llama-tuner works, when it runs
//! on mains power.
//!
//! Benchmarks and trials take minutes, and an idle machine dims its display
//! and then sleeps or drops into a low-power state. On the development Mac,
//! a tune left alone ran most of its trials in macOS's "DarkWake" state at a
//! tenth of the usual speed, and one prompt took 15 minutes because the
//! machine slept through it. So `tune` holds a [`KeepAwake`] while it works,
//! the way installers and backup tools do. On battery the system sleeps as
//! usual: draining a laptop to measure it is not the tuner's call. The
//! display may still turn off; only system sleep is held off.

/// While this value exists and the computer runs on mains power, the system
/// does not sleep. Dropping it lets the system sleep again.
pub struct KeepAwake {
    #[cfg(target_os = "macos")]
    caffeinate: Option<std::process::Child>,
    #[cfg(target_os = "windows")]
    held: bool,
}

impl KeepAwake {
    /// Best effort: if the operating system refuses, measuring goes on, and
    /// a run the machine slept through is detected and discarded.
    pub fn new() -> Self {
        #[cfg(target_os = "macos")]
        {
            // `caffeinate` ships with macOS. `-s` prevents system sleep, and
            // macOS applies it only while on AC power (caffeinate(8)), so
            // unplugging mid-tune ends the hold by itself. `-w` ties it to
            // this process, so it exits with llama-tuner even if llama-tuner
            // is killed before it can stop it.
            let caffeinate = std::process::Command::new("/usr/bin/caffeinate")
                .arg("-s")
                .arg("-w")
                .arg(std::process::id().to_string())
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .ok();
            Self { caffeinate }
        }
        #[cfg(target_os = "windows")]
        {
            // Windows has no AC-only hold, so look once, at the start.
            let held = win::on_ac_power();
            if held {
                win::hold(true);
            }
            Self { held }
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            Self {}
        }
    }
}

impl Default for KeepAwake {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for KeepAwake {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(mut child) = self.caffeinate.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        #[cfg(target_os = "windows")]
        if self.held {
            win::hold(false);
        }
    }
}

#[cfg(target_os = "windows")]
mod win {
    use ::windows::Win32::System::Power::{
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED, GetSystemPowerStatus, SYSTEM_POWER_STATUS,
        SetThreadExecutionState,
    };

    /// Whether the computer runs on mains power: `ACLineStatus` 1 is
    /// online, 0 offline and 255 unknown (Microsoft's documentation of
    /// `SYSTEM_POWER_STATUS`). Unknown counts as battery, the safe side.
    pub fn on_ac_power() -> bool {
        let mut status = SYSTEM_POWER_STATUS::default();
        // SAFETY: the call writes only into `status`, which lives on this
        // stack frame for the whole call.
        unsafe { GetSystemPowerStatus(&mut status) }.is_ok() && status.ACLineStatus == 1
    }

    /// `SetThreadExecutionState` with `ES_CONTINUOUS` keeps its flags until
    /// the next such call from the same thread, or until the thread ends;
    /// `ES_SYSTEM_REQUIRED` holds off idle sleep, and `ES_CONTINUOUS` alone
    /// clears it again (Microsoft's documentation of the function).
    pub fn hold(on: bool) {
        let flags = if on {
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        } else {
            ES_CONTINUOUS
        };
        // SAFETY: the call takes flags by value and touches no memory of
        // ours; a zero return (failure) only means sleep is not held off.
        unsafe {
            SetThreadExecutionState(flags);
        }
    }
}
