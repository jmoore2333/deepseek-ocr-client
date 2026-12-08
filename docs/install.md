# Installing DeepSeek-OCR-2 Client

Download the installer for your system from the
[Releases page](https://github.com/jmoore2333/deepseek-ocr-client/releases).
The builds are not signed with an Apple or Microsoft certificate, so macOS and
Windows warn you the first time. This page explains what to expect and how to
check that the file you downloaded is the one that was published.

## Supported systems

| System | Requirement | Installer |
| ------ | ----------- | --------- |
| macOS | macOS 14 Sonoma or newer on Apple silicon (M1 or newer) | `DeepSeek-OCR-2-Client-<version>-mac-arm64.dmg` |
| Windows | Windows 10 or 11, x64, with a supported NVIDIA GPU and driver (below) | `DeepSeek-OCR-2-Client-<version>-win-x64.exe` |
| Linux | x64 with a supported NVIDIA GPU and driver (below) | `.deb` for Debian and Ubuntu, or the `.AppImage` |

Supported NVIDIA GPUs and minimum drivers (Windows and Linux). The GPU also
needs about 8 GB of video memory:

| NVIDIA GPU | Compute capability | Driver on Windows | Driver on Linux |
| ---------- | ------------------ | ----------------- | --------------- |
| Pascal to Hopper: GeForce GTX 10 series up to RTX 40 series | 6.0 to 9.x | 527.41 or newer | 525.60.13 or newer |
| Blackwell: GeForce RTX 50 series and newer data-center GPUs | 10.0 to 12.x | 570.65 or newer | 570.26 or newer |

NVIDIA lists the compute capability of every GPU at
<https://developer.nvidia.com/cuda-gpus>. First-run setup checks the GPU and
driver before it downloads anything, and tells you what is missing if your
computer is not supported.

Not supported: Intel Macs, macOS 13 and older, Windows or Linux computers
without an NVIDIA GPU (CPU-only), ARM Windows or Linux, and NVIDIA GPUs below
compute capability 6.0.

Maxwell GPUs (GeForce GTX 750 and 900 series, compute capability 5.x) are a
known gap: setup accepts them, because the CUDA 12.4 runtime supports compute
capability 5.0 and newer, but the OCR model then refuses to load. Do not
install the app on these GPUs.

You do not need to install Python, CUDA or the model yourself. On first launch
the app sets up its own Python environment, and **Load Model** downloads the
model. That needs an internet connection and can take a while; keep the app
open until it reports that it is ready. Download size and disk space for setup
and the model together (estimates):

| System | Download | Disk space needed |
| ------ | -------- | ----------------- |
| Apple silicon Mac | about 4.4 GB | about 6 GB |
| Windows, NVIDIA (CUDA 12.4) | about 9.5 GB | about 13 GB |
| Windows, Blackwell (CUDA 12.8) | about 10.2 GB | about 14.5 GB |
| Linux, NVIDIA (CUDA 12.4) | about 10 GB | about 14.5 GB |
| Linux, Blackwell (CUDA 12.8) | about 12.7 GB | about 17.5 GB |

**Run Preflight** in the app shows the numbers for your computer before
anything is downloaded.

## Check the download (recommended)

Each release lists a `SHA256SUMS.txt` file with the SHA-256 checksum of every
installer. Compute the checksum of your download and compare it with the line
for that file name:

- macOS: `shasum -a 256 ~/Downloads/DeepSeek-OCR-2-Client-*.dmg`
- Windows (PowerShell): `Get-FileHash $HOME\Downloads\DeepSeek-OCR-2-Client-*.exe -Algorithm SHA256`
- Linux: in the download folder, `sha256sum --check --ignore-missing SHA256SUMS.txt`

If the checksums differ, do not open the file: download it again from the
Releases page, and open an issue if it still differs.

## macOS

1. Open the `.dmg` and drag **DeepSeek-OCR-2 Client** into **Applications**.
2. Open the app from Applications. macOS says it cannot verify that the app is
   free of malware ("Apple could not verify ..." or "... cannot be opened
   because the developer cannot be verified"). Choose **Done** or **Cancel**,
   not **Move to Trash**.
3. Open **System Settings > Privacy & Security**, scroll to **Security**, and
   click **Open Anyway** next to the message about DeepSeek-OCR-2 Client
   (it is shown for about an hour after the attempt). Confirm with your password
   or Touch ID, then choose **Open** in the next dialog.

You only do this once per installed version. On macOS 14 you can also
Control-click the app in Applications, choose **Open**, then **Open** again.

Why: the app is signed "ad hoc" rather than with a paid Apple Developer ID and
is not notarized, so Gatekeeper rejects it until you allow it. That is expected.

**"... is damaged and can't be opened"** is a different message. Releases before
2.1.0 had a broken signature and showed it when downloaded with a browser. From
2.1.0 on, it means the
file was corrupted or altered after it was published: delete it, download it
again and check its checksum. Do not bypass this message with `xattr` for a
2.1.0 or newer build; open an issue if a fresh, verified download shows it.

## Windows

1. Run `DeepSeek-OCR-2-Client-<version>-win-x64.exe`. If your browser warns that
   the file is not commonly downloaded, choose to keep it (Edge: **...** >
   **Keep** > **Show more** > **Keep anyway**).
2. Microsoft Defender SmartScreen shows "Windows protected your PC". Click
   **More info**, check that the file name is the one you downloaded, then click
   **Run anyway**.
3. Follow the installer. You can install for your account only (no administrator
   rights needed) or for all users, and choose the folder.

Smart App Control (Windows 11) blocks unsigned apps and has no per-app
exception, so the installer cannot run while it is on. Organisations that use
AppLocker or App Control for Business may block it too; ask your IT department.

## Linux

The `.deb` package is recommended on Debian and Ubuntu:

```bash
sudo apt install ./DeepSeek-OCR-2-Client-<version>-linux-amd64.deb
```

It installs to `/opt/DeepSeek-OCR-2 Client`, adds a menu entry, and puts
`deepseek-ocr-client` on your PATH. Remove it with
`sudo apt remove deepseek-ocr-client`.

The AppImage runs without installation:

```bash
chmod +x DeepSeek-OCR-2-Client-<version>-linux-x86_64.AppImage
./DeepSeek-OCR-2-Client-<version>-linux-x86_64.AppImage
```

- It needs FUSE 2: `sudo apt install libfuse2t64` on Ubuntu 24.04
  (`libfuse2` on older releases).
- On Ubuntu 23.10 and newer, AppArmor blocks the unprivileged user namespaces
  that Chromium's sandbox uses, and an AppImage cannot ship the setuid sandbox
  helper the `.deb` uses. If the AppImage exits at start with a sandbox error,
  use the `.deb` instead. Starting it with `--no-sandbox` also works but turns
  off Chromium's sandbox for the app's windows, which removes a layer of
  protection against malicious document content; it is not recommended.

## Where your data is

The app keeps its Python environment, the downloaded model and **all OCR results**
(the `outputs` folder: one `queue_<date>_<time>` folder per queue run and one
`single_<date>_<time>` folder per single OCR) in its
data folder:

| System | Data folder |
| ------ | ----------- |
| macOS | `~/Library/Application Support/deepseek-ocr-client/ocr-data` |
| Windows | `%LOCALAPPDATA%\deepseek-ocr-client` |
| Linux | `~/.local/share/deepseek-ocr-client` (or `$XDG_DATA_HOME/deepseek-ocr-client`) |

Set the environment variable `DEEPSEEK_OCR_DATA_DIR` to use another folder.
Small settings files stay in the app's settings folder
(`~/Library/Application Support/deepseek-ocr-client`, `%APPDATA%\deepseek-ocr-client`
or `~/.config/deepseek-ocr-client`). On Windows, `open_latest_queue.bat` in the
source tree opens the newest queue results folder.

## Uninstalling

Uninstalling never deletes your results without asking:

- **macOS**: drag the app from Applications to the Trash. The data folder stays;
  delete it yourself once you have copied out any results you want to keep.
- **Windows**: use **Settings > Apps > Installed apps** (**Apps & features** on
  Windows 10). The uninstaller asks whether to also delete the data folder; the
  default answer is **No**, and it never asks during an update. A folder set
  with `DEEPSEEK_OCR_DATA_DIR` is never deleted.
- **Linux**: `sudo apt remove deepseek-ocr-client` (or delete the AppImage).
  The data and settings folders stay.
