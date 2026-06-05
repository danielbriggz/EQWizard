SetCompressor /SOLID lzma
SetCompressorDictSize 64

!include "MUI2.nsh"

; --- Installer Metadata ---
Name "EQ Wizard"
OutFile "EQWizard_Installer.exe"
InstallDir "$PROGRAMFILES64\EQWizard"
RequestExecutionLevel admin

; --- Modern UI Pages ---
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_LANGUAGE "English"

; --- Install Section ---
Section "Install"

    SetOutPath "$INSTDIR"
    File "dist\EQWizard\EQWizard.exe"
    File "EQWiz.ico"

    SetOutPath "$INSTDIR\_internal"
    File /r "dist\EQWizard\_internal\*.*"

    CreateDirectory "$DOCUMENTS\EQ Wizard"
    CreateDirectory "$DOCUMENTS\EQ Wizard\input"
    CreateDirectory "$DOCUMENTS\EQ Wizard\output"

    CreateShortcut "$DESKTOP\EQ Wizard.lnk" "$INSTDIR\EQWizard.exe" "" "$INSTDIR\EQWiz.ico" 0

    WriteUninstaller "$INSTDIR\Uninstall.exe"

    ; Enable UTF-8 code page for console output
    WriteRegStr HKLM "Software\Microsoft\Windows NT\CurrentVersion\AppCompatFlags\Layers" \
        "$INSTDIR\EQWizard.exe" "~ UTF8"

    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\EQWizard" \
        "DisplayName" "EQ Wizard"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\EQWizard" \
        "UninstallString" "$INSTDIR\Uninstall.exe"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\EQWizard" \
        "DisplayVersion" "1.0.0"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\EQWizard" \
        "Publisher" "EQ Wizard"

SectionEnd

; --- Uninstall Section ---
Section "Uninstall"

    Delete "$INSTDIR\EQWizard.exe"
    Delete "$INSTDIR\EQWiz.ico"
    Delete "$INSTDIR\Uninstall.exe"
    RMDir /r "$INSTDIR\_internal"
    RMDir "$INSTDIR"

    Delete "$DESKTOP\EQ Wizard.lnk"

    DeleteRegKey HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\EQWizard"

    ; Documents\EQ Wizard is intentionally preserved to keep user files intact

SectionEnd