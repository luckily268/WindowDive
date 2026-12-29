package main

import (
	"flag"
	"os"
	"path/filepath"

	"miniskydive/launcher"
)

func main() {
	phone := flag.Bool("phone", false, "Start Windive targeting Android Phone over ADB")
	port := flag.Int("port", launcher.DefaultPort, "Local Windive brain port")
	flag.Parse()

	exePath, err := os.Executable()
	if err != nil {
		showWindowsError("Unable to locate Windive executable path.")
		os.Exit(1)
	}
	rootDir := filepath.Dir(exePath)
	if err := launcher.LaunchApp(rootDir, *phone, *port); err != nil {
		if os.Getenv("WINDIVE_VERIFY_START") != "1" {
			showWindowsError("Windive launch error:\n" + err.Error())
		}
		os.Exit(1)
	}
}
