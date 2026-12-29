package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"miniskydive/launcher"
)

func psSingleQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", "''") + "'"
}

func createShortcuts(installDir string, upgrade bool) {
	exe := filepath.Join(installDir, "Windive.exe")
	ico := filepath.Join(installDir, "assets", "Windive.ico") + ",0"
	ps := fmt.Sprintf(`
$sh = New-Object -ComObject WScript.Shell
$root = %s
$upgrade = $%t
foreach ($dir in @($sh.SpecialFolders('Desktop'), $sh.SpecialFolders('Programs'))) {
  if ($dir) {
    $old = Join-Path $dir 'MiniSkydive.lnk'
    $owned = (Test-Path -LiteralPath $old) -and $sh.CreateShortcut($old).TargetPath -eq (Join-Path $root 'MiniSkydive.exe')
    $link = Join-Path $dir 'Windive.lnk'
    if ($upgrade -and !$owned -and !(Test-Path -LiteralPath $link)) { continue }
    if ((Test-Path -LiteralPath $link) -and $sh.CreateShortcut($link).TargetPath -ne (Join-Path $root 'Windive.exe')) { continue }
    $lnk = $sh.CreateShortcut($link)
    $lnk.TargetPath = %s
    $lnk.WorkingDirectory = %s
    $lnk.IconLocation = %s
    $lnk.Description = 'Windive — Real-Time Voice & Vision Desktop + Phone Agent'
    $lnk.Save()
    if ($owned) { [IO.File]::Delete($old) }
  }
}
`, psSingleQuote(installDir), upgrade, psSingleQuote(exe), psSingleQuote(installDir), psSingleQuote(ico))
	cmd := exec.Command("powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps)
	launcher.ConfigureBackgroundProcess(cmd)
	_ = cmd.Run()
}

// Only replace files shipped in the package. Keep user configuration,
// conversations, logs and the existing Python runtime in place.
func applyFiles(stage, root, backup string, launch func() error) (err error) {
	type change struct {
		target, saved string
		installed     bool
	}
	var changes []change
	defer func() {
		if err == nil {
			return
		}
		for i := len(changes) - 1; i >= 0; i-- {
			c := changes[i]
			if c.installed {
				if e := os.Remove(c.target); e != nil {
					err = errors.Join(err, e)
				}
			}
			if c.saved != "" {
				if e := os.Rename(c.saved, c.target); e != nil {
					err = errors.Join(err, e)
				}
			}
		}
	}()
	// Retire the old executable in the same rollback transaction as the new one.
	if launcher.IsInstallation(root) {
		if _, e := os.Stat(filepath.Join(stage, "Windive.exe")); e == nil {
			legacy := filepath.Join(root, "MiniSkydive.exe")
			if info, e := os.Lstat(legacy); e == nil && info.Mode().IsRegular() {
				saved := filepath.Join(backup, "MiniSkydive.exe")
				if e := os.MkdirAll(backup, 0700); e != nil {
					return e
				}
				if e := os.Rename(legacy, saved); e != nil {
					return e
				}
				changes = append(changes, change{target: legacy, saved: saved})
			}
		}
	}
	err = filepath.WalkDir(stage, func(path string, d os.DirEntry, e error) error {
		if e != nil || path == stage {
			return e
		}
		rel, e := filepath.Rel(stage, path)
		if e != nil {
			return e
		}
		target := filepath.Join(root, rel)
		info, statErr := os.Lstat(target)
		if statErr != nil && !os.IsNotExist(statErr) {
			return statErr
		}
		if info != nil && (info.Mode()&os.ModeSymlink != 0 || info.IsDir() != d.IsDir()) {
			return fmt.Errorf("无法替换 %s", target)
		}
		if d.IsDir() {
			if info != nil {
				return nil
			}
			return os.Mkdir(target, 0755)
		}
		c := change{target: target}
		if info != nil {
			if rel == "config.toml" {
				return nil
			}
			c.saved = filepath.Join(backup, rel)
			if e := os.MkdirAll(filepath.Dir(c.saved), 0755); e != nil {
				return e
			}
			if e := os.Rename(target, c.saved); e != nil {
				return e
			}
		}
		changes = append(changes, c)
		if e := os.Rename(path, target); e != nil {
			return e
		}
		changes[len(changes)-1].installed = true
		return nil
	})
	if err != nil {
		return err
	}
	return launch()
}

func busyReason(root string, port int) string {
	if launcher.LogInUse(filepath.Join(root, "runs", "client.log")) {
		return "客户端仍在使用中。请等待任务或保存完成。若旧版不支持自动退出，请从托盘退出。"
	}
	if launcher.LogInUse(filepath.Join(root, "runs", "brain.log")) {
		return "后台服务尚未退出。请检查其他客户端或 API 会话，结束后重试。"
	}
	if port != 0 && !launcher.CanBindLoopbackPort(port) {
		return fmt.Sprintf("本机端口 %d 尚未释放，请稍后重试。", port)
	}
	return ""
}

func busy(root string, port int) bool {
	return busyReason(root, port) != ""
}

var cancelled = errors.New("installation cancelled")

func prepareWork(work string) error {
	info, err := os.Lstat(work)
	if os.IsNotExist(err) {
		return os.Mkdir(work, 0700)
	}
	if err != nil {
		return err
	}
	if !info.IsDir() || info.Mode()&os.ModeSymlink != 0 || hasFiles(filepath.Join(work, "previous")) {
		return fmt.Errorf("检测到未完成的安装，已保留恢复文件，请检查 %s", work)
	}
	entries, err := os.ReadDir(work)
	if err != nil {
		return err
	}
	// A legacy uninstaller also uses this directory. Only reclaim an old
	// empty marker or our own abandoned staging tree under the exclusive lease.
	if len(entries) == 0 && time.Since(info.ModTime()) > 10*time.Minute {
		return nil
	}
	marker, err := os.ReadFile(filepath.Join(work, ".windive-stage"))
	if err != nil || string(marker) != "1" {
		return fmt.Errorf("已有安装或卸载正在进行，请稍后重试。%s", work)
	}
	for _, entry := range entries {
		if entry.Name() != ".windive-stage" && entry.Name() != "new" && entry.Name() != "previous" {
			return fmt.Errorf("上次安装有未识别的文件，已保留 %s", work)
		}
	}
	if err := os.RemoveAll(filepath.Join(work, "new")); err != nil {
		return err
	}
	return nil
}

func install(root string, port int, prepared, launch func() error) error {
	if err := os.MkdirAll(root, 0755); err != nil {
		return err
	}
	work := filepath.Join(root, ".miniskydive-install")
	lease, err := launcher.MaintenanceLease(filepath.Join(root, ".windive-maintenance.lock"))
	if err != nil {
		return fmt.Errorf("无法取得安装锁，请检查是否正在更新或卸载: %w", err)
	}
	defer lease.Close()
	if err := prepareWork(work); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(work, ".windive-stage"), []byte("1"), 0600); err != nil {
		return err
	}
	stage, backup := filepath.Join(work, "new"), filepath.Join(work, "previous")
	// Keep recovery files if rollback itself fails.
	defer func() {
		if !hasFiles(backup) {
			os.RemoveAll(work)
		}
	}()
	if _, err := launcher.ExtractZipSafely(embeddedPayload, stage, "Windive-Windows/"); err != nil {
		return err
	}
	if registerInstall {
		var files []string
		if err := filepath.WalkDir(stage, func(path string, d os.DirEntry, err error) error {
			if err != nil || d.IsDir() {
				return err
			}
			rel, err := filepath.Rel(stage, path)
			files = append(files, rel)
			return err
		}); err != nil {
			return err
		}
		data, err := json.Marshal(files)
		if err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(stage, ".installed-files.json"), data, 0600); err != nil {
			return err
		}
	}
	if prepared != nil {
		if err := prepared(); err != nil {
			return err
		}
	}
	for busy(root, port) {
		if registerInstall {
			cmd := exec.Command("powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
				"-File", filepath.Join(stage, "windows", "prepare_maintenance.ps1"), "-InstallRoot", root)
			launcher.ConfigureBackgroundProcess(cmd)
			_ = cmd.Run() // Always recheck the locks ourselves, including on script failure.
		}
		deadline := time.Now().Add(3 * time.Second)
		for busy(root, port) && time.Now().Before(deadline) {
			time.Sleep(200 * time.Millisecond)
		}
		if reason := busyReason(root, port); reason != "" && !launcher.InstallDialog(reason, true) {
			return cancelled
		}
	}
	if err := applyFiles(stage, root, backup, launch); err != nil {
		return err
	}
	// A cleanup failure after launch must never trigger a second launch.
	_ = os.RemoveAll(backup)
	return nil
}

func hasFiles(dir string) bool {
	if _, err := os.Stat(dir); os.IsNotExist(err) {
		return false
	}
	return filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if !d.IsDir() {
			return errors.New("backup retained")
		}
		return nil
	}) != nil
}

var registerInstall bool

func main() {
	extractOnly := flag.String("extract-to", "", "Extract payload to directory without launching (for testing/CI)")
	noShortcut := flag.Bool("no-shortcut", false, "Skip Desktop/Start Menu shortcut creation")
	phone := flag.Bool("phone", false, "Launch in Android Phone ADB mode after install")
	updateDir := flag.String("update-dir", "", "Upgrade the requesting Windows installation")
	port := flag.Int("port", 0, "Wait for the current backend to exit")
	stageFirst := flag.Bool("stage-first", false, "Validate staged update before asking the client to exit")
	flag.Parse()

	if *extractOnly != "" {
		if err := install(*extractOnly, 0, nil, func() error { return nil }); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	registerInstall = true
	root, err := launcher.ResolveInstallDir()
	var prepared func() error
	resume := false
	if *updateDir != "" {
		waitClient := func() error {
			line, _ := bufio.NewReader(io.LimitReader(os.Stdin, 9)).ReadString('\n')
			if line != "install\n" {
				return cancelled
			}
			resume = true
			return nil
		}
		if *stageFirst {
			prepared = func() error {
				if _, e := fmt.Fprintln(os.Stdout, "ready"); e != nil {
					return cancelled
				}
				return waitClient()
			}
		} else if waitClient() != nil {
			return
		}
		root, err = filepath.Abs(*updateDir)
		if err != nil || !launcher.IsInstallation(root) || *port < 1 || *port > 65535 {
			err = errors.New("更新目录或后端端口无效")
		}
	}
	if err == nil {
		if !*stageFirst {
			fmt.Println("Installing Windive...", root)
		}
		err = install(root, *port, prepared, func() error {
			args := []string{}
			if *phone {
				args = append(args, "--phone")
			}
			if *updateDir != "" {
				args = append(args, "--port", strconv.Itoa(*port))
			}
			cmd := exec.Command(filepath.Join(root, "Windive.exe"), args...)
			cmd.Dir = root
			cmd.Env = append(os.Environ(), "WINDIVE_VERIFY_START=1")
			return cmd.Run()
		})
	}
	if err == cancelled {
		return
	}
	if err != nil {
		if resume && !busy(root, *port) && !hasFiles(filepath.Join(root, ".miniskydive-install", "previous")) && launcher.IsInstallation(root) {
			for _, name := range []string{"Windive.exe", "MiniSkydive.exe"} {
				cmd := exec.Command(filepath.Join(root, name), "--port", strconv.Itoa(*port))
				cmd.Dir = root
				if cmd.Start() == nil {
					break
				}
			}
		}
		if *stageFirst && !resume {
			fmt.Fprintln(os.Stdout, "failed")
			os.Exit(1)
		}
		launcher.InstallDialog("安装未完成。请检查目录权限和磁盘空间，或退出其他实例后重试。\n"+err.Error(), false)
		os.Exit(1)
	}
	script := filepath.Join(root, "windows", "uninstall.ps1")
	register := exec.Command("powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script, "-Register")
	launcher.ConfigureBackgroundProcess(register)
	if err := register.Run(); err != nil {
		launcher.InstallDialog("已安装，但未能注册卸载入口。", false)
	}
	if !*noShortcut {
		createShortcuts(root, *updateDir != "")
	}
}
