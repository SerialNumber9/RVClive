Unicode true
Name "RVClive"
OutFile "build\application.exe"
InstallDir "$LOCALAPPDATA\Programs\RVClive"
RequestExecutionLevel user
Icon "desktop\src-tauri\icons\icon.ico"
Page license
LicenseData "LICENSE"
Page directory
Page instfiles
UninstPage uninstConfirm
UninstPage instfiles
Section
  SetOutPath "$INSTDIR"
  File "desktop\src-tauri\target\release\RVClive.exe"
  Delete "$INSTDIR\setup-runtime.ps1"
  File "LICENSE"
  File "README.zh-CN.md"
  SetOutPath "$INSTDIR\src\rvclive"
  File /r /x __pycache__ /x *.pyc "src\rvclive\*.*"
  SetOutPath "$INSTDIR"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  CreateShortcut "$SMPROGRAMS\RVClive.lnk" "$INSTDIR\RVClive.exe"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\RVClive" "DisplayName" "RVClive"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\RVClive" "DisplayVersion" "0.3.2"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\RVClive" "UninstallString" '"$INSTDIR\Uninstall.exe"'
SectionEnd
Section "Uninstall"
  Delete "$SMPROGRAMS\RVClive.lnk"
  Delete "$INSTDIR\RVClive.exe"
  Delete "$INSTDIR\setup-runtime.ps1"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\README.zh-CN.md"
  RMDir /r "$INSTDIR\src\rvclive"
  RMDir "$INSTDIR\src"
  IfFileExists "$LOCALAPPDATA\RVClive\runtime\verified.txt" 0 +2
  RMDir /r "$LOCALAPPDATA\RVClive\runtime"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\RVClive"
SectionEnd
