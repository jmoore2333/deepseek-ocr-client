; NSIS customizations, included by electron-builder (package.json build.nsis.include).
;
; The app keeps its Python runtime, the downloaded model and ALL OCR results in a
; data folder outside the install directory: %LOCALAPPDATA%\deepseek-ocr-client,
; unless DEEPSEEK_OCR_DATA_DIR points somewhere else. Uninstalling keeps that folder
; unless the user explicitly agrees to delete it:
; - never asked during an update (the old version's uninstaller runs then);
; - the question defaults to "No", and silent uninstalls (/S) answer "No";
; - only the default folder is ever offered. A DEEPSEEK_OCR_DATA_DIR location may be
;   a folder that also holds the user's other files, so it is only mentioned;
; - if the default folder is itself a link (junction/symlink) it is left alone, and
;   the deletion uses `rmdir /s /q`, which removes links inside the folder without
;   following them (NSIS's own RMDir /r would delete the link targets' contents);
; - nothing else is removed (the small settings folder in %APPDATA% stays, unless
;   the uninstaller is run with electron-builder's --delete-app-data option).

!macro customUnInstall
  ${ifNot} ${isUpdated}
    Push $0
    Push $1
    Push $2
    ReadEnvStr $0 LOCALAPPDATA
    ${if} $0 != ""
      StrCpy $0 "$0\deepseek-ocr-client"
      ; INVALID_FILE_ATTRIBUTES (-1) when absent; 0x10 = directory, 0x400 = reparse point.
      System::Call 'kernel32::GetFileAttributesW(w r0) i .r1'
      IntOp $2 $1 & 0x10
      ${if} $1 <> -1
      ${andIf} $2 <> 0
        IntOp $2 $1 & 0x400
        ${if} $2 <> 0
          MessageBox MB_OK|MB_ICONINFORMATION "The DeepSeek-OCR-2 Client data folder is a link to another location and was not removed:$\r$\n$\r$\n$0" /SD IDOK
        ${else}
          ${if} ${Cmd} `MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 "Also delete the DeepSeek-OCR-2 Client data folder?$\r$\n$\r$\n$0$\r$\n$\r$\nIt holds the downloaded model, the Python runtime and ALL OCR results (the outputs folder). Deleted files cannot be recovered.$\r$\n$\r$\nChoose No to keep it, for example to keep your results or to reinstall later." /SD IDNO IDYES`
            DetailPrint "Deleting data folder $0"
            nsExec::Exec `"$SYSDIR\cmd.exe" /d /c rmdir /s /q "$0"`
            Pop $2
            System::Call 'kernel32::GetFileAttributesW(w r0) i .r1'
            ${if} $1 <> -1
              MessageBox MB_OK|MB_ICONEXCLAMATION "Some files in the data folder could not be deleted (are they still in use?). Delete it manually:$\r$\n$\r$\n$0" /SD IDOK
            ${endif}
          ${else}
            DetailPrint "Kept data folder $0"
          ${endif}
        ${endif}
      ${endif}
    ${endif}
    ReadEnvStr $1 DEEPSEEK_OCR_DATA_DIR
    ${if} $1 != ""
      MessageBox MB_OK|MB_ICONINFORMATION "DEEPSEEK_OCR_DATA_DIR is set, so DeepSeek-OCR-2 Client may also have stored its runtime, models and OCR results in:$\r$\n$\r$\n$1$\r$\n$\r$\nThat folder was not touched. Delete it yourself if you no longer need it." /SD IDOK
    ${endif}
    Pop $2
    Pop $1
    Pop $0
  ${endif}
!macroend
