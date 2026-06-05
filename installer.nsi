; ─────────────────────────────────────────────
; EQ Wizard - NSIS Installer Script
; ─────────────────────────────────────────────

!include "MUI2.nsh"

; ── Installer Metadata ──
Name "EQ Wizard"
OutFile "EQWizard_Installer.exe"
InstallDir "$PROGRAMFILES64\EQWizard"
RequestExecutionLevel admin

; ── Modern UI Pages ──
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_LANGUAGE "English"

; ─────────────────────────────────────────────
; INSTALL SECTION
; ─────────────────────────────────────────────
Section "Install"

    ; ── Copy application files to Program Files ──
    SetOutPath "$INSTDIR"
    File "dist\EQWizard\EQWizard.exe"

    SetOutPath "$INSTDIR\_internal"
    File /r "dist\EQWizard\_internal\*.*"

    ; ── Create input/output workspace in Documents ──
    CreateDirectory "$DOCUMENTS\EQ Wizard"
    CreateDirectory "$DOCUMENTS\EQ Wizard\input"
    CreateDirectory "$DOCUMENTS\EQ Wizard\output"

    ; ── Create desktop shortcut pointing to exe ──
    CreateShortcut "$DESKTOP\EQ Wizard.lnk" "$INSTDIR\EQWizard.exe"

    ; ── Write uninstaller ──
    WriteUninstaller "$INSTDIR\Uninstall.exe"

    ; ── Register in Windows Add/Remove Programs ──
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\EQWizard" \
        "DisplayName" "EQ Wizard"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\EQWizard" \
        "UninstallString" "$INSTDIR\Uninstall.exe"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\EQWizard" \
        "DisplayVersion" "1.0.0"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\EQWizard" \
        "Publisher" "EQ Wizard"

SectionEnd

; ─────────────────────────────────────────────
; UNINSTALL SECTION
; ─────────────────────────────────────────────
Section "Uninstall"

    ; ── Remove application files ──
    Delete "$INSTDIR\EQWizard.exe"
    Delete "$INSTDIR\Uninstall.exe"
    RMDir /r "$INSTDIR\_internal"
    RMDir "$INSTDIR"

    ; ── Remove desktop shortcut ──
    Delete "$DESKTOP\EQ Wizard.lnk"

    ; ── Remove Add/Remove Programs entry ──
    DeleteRegKey HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\EQWizard"

    ; ── Note: Documents/EQ Wizard is intentionally left intact ──
    ; ── to preserve the user's input/output files on uninstall ──

SectionEnd