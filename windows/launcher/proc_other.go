//go:build !windows

package launcher

import "os/exec"
import "os"

func MaintenanceLease(path string) (*os.File, error) {
	return os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0600)
}

func LogInUse(string) bool { return false }

func InstallDialog(string, bool) bool { return false }

func ConfigureBackgroundProcess(_ *exec.Cmd) {}

func TerminateProcessTree(cmd *exec.Cmd) {
	if cmd != nil && cmd.Process != nil {
		_ = cmd.Process.Kill()
	}
}
