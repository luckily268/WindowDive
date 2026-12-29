package main

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestApplyFiles(t *testing.T) {
	for _, fail := range []bool{false, true} {
		root, stage, backup := t.TempDir(), t.TempDir(), t.TempDir()
		write := func(dir, name, body string) {
			if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0644); err != nil {
				t.Fatal(err)
			}
		}
		check := func(name, expected string) {
			b, err := os.ReadFile(filepath.Join(root, name))
			if err != nil || string(b) != expected {
				t.Fatalf("unexpected %s: %s %v", name, b, err)
			}
		}
		write(root, "config.toml", "custom")
		write(root, "MiniSkydive.exe", "old")
		write(root, "history", "keep")
		write(stage, "config.toml", "default")
		write(stage, "MiniSkydive.exe", "new")
		write(stage, "added", "extra")
		err := applyFiles(stage, root, backup, func() error {
			check("MiniSkydive.exe", "new")
			check("added", "extra")
			if fail {
				return errors.New("could not launch")
			}
			return nil
		})
		if (err != nil) != fail {
			t.Fatal(err)
		}
		check("config.toml", "custom")
		check("history", "keep")
		if fail {
			check("MiniSkydive.exe", "old")
			if _, err := os.Stat(filepath.Join(root, "added")); !os.IsNotExist(err) {
				t.Fatal("rollback left extra file")
			}
		} else {
			check("MiniSkydive.exe", "new")
		}
	}
}

func TestUpgradeRenamesLegacyLauncherAndCanRollBack(t *testing.T) {
	for _, fail := range []bool{true, false} {
		root, stage, backup := t.TempDir(), t.TempDir(), t.TempDir()
		if err := os.Mkdir(filepath.Join(root, "runtime"), 0755); err != nil {
			t.Fatal(err)
		}
		old := filepath.Join(root, "MiniSkydive.exe")
		fresh := filepath.Join(root, "Windive.exe")
		for _, path := range []string{old, filepath.Join(root, "runtime", "uv.exe"), filepath.Join(stage, "Windive.exe")} {
			if err := os.WriteFile(path, []byte("fixture"), 0600); err != nil {
				t.Fatal(err)
			}
		}
		err := applyFiles(stage, root, backup, func() error {
			if fail {
				return errors.New("boot failed")
			}
			return nil
		})
		_, oldErr := os.Stat(old)
		_, newErr := os.Stat(fresh)
		if (err != nil) != fail || (oldErr == nil) != fail || (newErr == nil) == fail {
			t.Fatalf("fail=%v apply=%v old=%v new=%v", fail, err, oldErr, newErr)
		}
	}
}

func TestAbandonedStageVersusRecovery(t *testing.T) {
	work := t.TempDir()
	if err := prepareWork(work); err == nil {
		t.Fatal("active legacy installation ignored")
	}
	if err := os.WriteFile(filepath.Join(work, ".windive-stage"), []byte("1"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(work, "new"), 0700); err != nil {
		t.Fatal(err)
	}
	if err := prepareWork(work); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(work, "previous"), 0700); err != nil {
		t.Fatal(err)
	}
	recovery := filepath.Join(work, "previous", "config.toml")
	if err := os.WriteFile(recovery, []byte("backup"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := prepareWork(work); err == nil {
		t.Fatal("overwrote pending recovery")
	}
	if data, err := os.ReadFile(recovery); err != nil || string(data) != "backup" {
		t.Fatal("lost backup")
	}
}

func TestBusyWhileLogIsOpen(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("Windows handle sharing")
	}
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "runs"), 0755); err != nil {
		t.Fatal(err)
	}
	file, err := os.Create(filepath.Join(root, "runs", "client.log"))
	if err != nil {
		t.Fatal(err)
	}
	active := busy(root, 0)
	file.Close()
	if !active || busy(root, 0) {
		t.Fatal("incorrect running client detection")
	}
}

func TestPsSingleQuotePreservesWindowsBackslashesAndEscapesQuotes(t *testing.T) {
	in := `C:\Users\O'Connor$Dev\AppData\Local\Programs\MiniSkydive\MiniSkydive.exe`
	got := psSingleQuote(in)
	want := `'C:\Users\O''Connor$Dev\AppData\Local\Programs\MiniSkydive\MiniSkydive.exe'`
	if got != want {
		t.Fatalf("psSingleQuote(%s) = %s, want %s", in, got, want)
	}
	if strings.Contains(got, `\\`) {
		t.Fatalf("unexpected doubled backslashes in PowerShell single-quoted path: %s", got)
	}
}
