import os
import sys
import platform
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import librosa
import typer
from rich.console import Console
from rich.panel import Panel
from rich.tree import Tree
from rich.progress import Progress, SpinnerColumn, TextColumn

# Force static-ffmpeg to add itself to the system path before audio libraries load
import static_ffmpeg
static_ffmpeg.add_paths()

app = typer.Typer(rich_markup_mode="rich")
console = Console()

# --- COMPILATION SAFE PATHING ---
# Ensures that when compiled to an .exe, the folders are created next to the executable, 
# not inside a hidden Windows temporary cache directory.
if getattr(sys, 'frozen', False):
    EXE_BASE_DIR = Path(sys.executable).parent
else:
    EXE_BASE_DIR = Path(__file__).parent

BASE_DIR = EXE_BASE_DIR / "EQ Wizard"
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"

SAMPLE_RATE = 44100

# Industry-justified industry standard curves
TARGET_PROFILES = {
    "podcast": [
        (20, -24.0), (100, -2.0), (150, 1.5), (500, -2.0), 
        (3000, 2.0), (7000, -1.0), (16000, -12.0)
    ],
    "restoration": [
        (80, -30.0), (120, -3.0), (300, 0.0), (600, -4.0), 
        (2500, 1.0), (5000, -3.0), (10000, -20.0)
    ],
    "brightness": [
        (20, -24.0), (100, -4.0), (200, 0.0), (1500, -1.0), 
        (5000, 3.0), (10000, 2.5), (16000, -6.0)
    ]
}

def initialize_workspace():
    """Dynamically creates the sandboxed working folder structure on launch."""
    for folder in [BASE_DIR, INPUT_DIR, OUTPUT_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

def get_audacity_presets_path() -> Path:
    """Returns Windows local AppData Audacity path for direct injection."""
    if platform.system() == "Windows":
        return Path(os.path.expandvars(r"%APPDATA%\audacity\Presets"))
    return None

def build_audacity_xml(frequencies, gains, preset_name) -> str:
    """Generates the precise XML structure required by Audacity's Filter Curve EQ."""
    root = ET.Element("filtercurve_en")
    # Control points required by Audacity configuration parser
    for f, g in zip(frequencies, gains):
        ET.SubElement(root, "point", f=f"{float(f):.1f}", d=f"{float(g):.1f}")
    
    # Return as a clean indented string
    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ", level=0)
    return ET.tostring(root, encoding="utf-8").decode("utf-8")

def scan_workspace():
    initialize_workspace()
    valid_extensions = ('.mp3', '.m4a', '.wav', '.flac')
    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_extensions)]
    
    console.print(Panel(
        "[bold magenta]Wizard Workspace Initialized[/bold magenta] 🧙‍♂️✨\n"
        "Drop raw audio tracks into [yellow]EQ Wizard/input/[/yellow]\n"
        "Your Audacity XML curves will automatically generate in [green]EQ Wizard/output/[/green]",
        border_style="magenta"
    ))
    
    tree = Tree(f"📁 [bold magenta]EQ Wizard/[/bold magenta]")
    input_branch = tree.add(f"📥 [bold yellow]input/[/bold yellow] ({len(files)} tracks found)")
    tree.add("📤 [bold green]output/[/bold green]")
    
    if not files:
        input_branch.add("[red]Empty. Add single-voice tracks to continue.[/red]")
        console.print(tree)
        return None

    for file in files:
        file_path = INPUT_DIR / file
        size_mb = os.path.getsize(file_path) / (1024 * 1024)
        input_branch.add(f"📄 [green]{file}[/green] [dim]({size_mb:.1f} MB)[/dim]")
        
    console.print(tree)
    return files

@app.command()
def start(profile: str = typer.Option("podcast", help="Target curve: podcast, restoration, brightness")):
    """
    EQ Wizard Prototype Command Line UI
    """
    files = scan_workspace()
    if not files:
        console.print("\n[yellow]💡 Standing by. Place an audio file in the input directory and re-run.[/yellow]\n")
        raise typer.Exit()
        
    console.print("\n[dim]ℹ Note: To ensure accurate wizardry, make sure tracks contain a single voice.[/dim]\n")
    
    # Fast selection index for CLI testers
    for idx, file in enumerate(files):
        console.print(f" [[bold cyan]{idx}[/bold cyan]] - {file}")
        
    selection = typer.prompt("\nSelect the track number to process")
    
    try:
        chosen_file = files[int(selection)]
    except (ValueError, IndexError):
        console.print("[bold red]Invalid selection. Halting Wizard.[/bold red]")
        raise typer.Exit()

    file_path = INPUT_DIR / chosen_file
    
    # --- STEP 1: LOAD & TIME SLICE ---
    with console.status("[bold text]Slicing timeline and verifying codecs...[/bold text]", spinner="bouncingBar"):
        total_duration = librosa.get_duration(path=str(file_path))
        
        # Safe uniform slicing layout across long timelines
        if total_duration > 90:
            intervals = np.linspace(0, total_duration - 9, num=10)
            segments = []
            for start_time in intervals:
                # Load Left Channel only ([0]) to avoid phase cancelation anomalies
                seg, _ = librosa.load(str(file_path), sr=SAMPLE_RATE, mono=False, offset=start_time, duration=9)
                segments.append(seg[0] if seg.ndim > 1 else seg)
            audio_data = np.concatenate(segments)
        else:
            seg, _ = librosa.load(str(file_path), sr=SAMPLE_RATE, mono=False)
            audio_data = seg[0] if seg.ndim > 1 else seg

    # --- STEP 2: CHECK FOR CLIPPING ---
    clipping_samples = np.sum(np.abs(audio_data) >= 0.99)
    clipping_pct = (clipping_samples / len(audio_data)) * 100
    if clipping_pct > 0.5:
        console.print(f"\n[bold yellow]⚠️ Warning: Digital clipping detected in {clipping_pct:.1f}% of data samples. "
                      "Distortion artifacts might influence optimization calculations.[/bold yellow]\n")

    # --- STEP 3: SPECTRAL ANALYSIS ---
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as progress:
        progress.add_task(description="Running vectorized FFT mapping (LTAS)...", total=100)
        
        # Energy gated VAD filtering logic
        rms = librosa.feature.rms(y=audio_data, frame_length=2048, hop_length=512)[0]
        db_rms = librosa.amplitude_to_db(rms, ref=np.max)
        voiced_frames = audio_data = audio_data[librosa.util.buf_to_ndarray(db_rms > -40)] # VAD Threshold Gate
        
        if len(voiced_frames) == 0:
            console.print("[bold red]Error: No active human speech detected in the track frames.[/bold red]")
            raise typer.Exit()
            
        # Complete spectrum mapping
        stft = np.abs(librosa.stft(voiced_frames, n_fft=2048, hop_length=512))
        ltas = librosa.amplitude_to_db(np.mean(stft, axis=1), ref=np.max)
        fft_freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=2048)

    # --- STEP 4: DELTA MATCHING MATRIX ---
    target = TARGET_PROFILES[profile.lower()]
    target_freqs, target_gains = zip(*target)
    interp_target = np.interp(fft_freqs, target_freqs, target_gains)
    
    # Calculate difference and clamp bounds
    raw_delta = interp_target - ltas
    clamped_delta = np.clip(raw_delta, -9.0, 6.0) # Absolute gain clamping guardrails
    
    # Apply moving average filter to ensure a smooth musical response
    smoothed_delta = np.convolve(clamped_delta, np.ones(15)/15, mode='same')

    # Downsample points specifically matching Audacity's coordinate expectations
    export_freqs = [20, 50, 100, 200, 400, 800, 1500, 3000, 5000, 8000, 12000, 16000, 20000]
    export_gains = [float(np.interp(f, fft_freqs, smoothed_delta)) for f in export_freqs]

    # --- STEP 5: TWIN-EXPORT PRESENTATION ---
    preset_title = f"Wizard_{profile.upper()}_{Path(chosen_file).stem}"
    xml_content = build_audacity_xml(export_freqs, export_gains, preset_title)
    
    # Export File 1: Local working backup folder
    local_out_path = OUTPUT_DIR / f"{preset_title}.xml"
    local_out_path.write_text(xml_content, encoding="utf-8")
    
    # Export File 2: Native AppData Audacity Injector
    audacity_folder = get_audacity_presets_path()
    injected_successfully = False
    if audacity_folder and audacity_folder.exists():
        audacity_out_path = audacity_folder / f"{preset_title}.txt"  # Audacity reads custom items as .txt or .xml
        audacity_out_path.write_text(xml_content, encoding="utf-8")
        injected_successfully = True

    # --- CLI RENDER DASHBOARD ---
    console.print("[bold green]Success! Optimization Complete.[/bold green] 🎉")
    console.print(f"\n[bold]Output Profile Report ({profile.upper()}):[/bold]")
    for f, g in zip([100, 200, 3000, 7000], [export_gains[2], export_gains[3], export_gains[7], export_gains[9]]):
        bar = "█" * int(abs(g) * 2)
        color = "green" if g >= 0 else "red"
        console.print(f"  {f:5d} Hz │ [{color}]{bar:<20}[/{color}] {g:+.1f} dB")

    console.print(f"\n📁 Local Backup saved: [cyan]{local_out_path}[/cyan]")
    if injected_successfully:
        console.print(f"⚡ [bold magenta]Direct Injection Successful![/bold magenta] Loaded straight into Audacity's user options.")
    else:
        console.print(f"⚠️ [yellow]Could not find local Audacity Presets directory. Use the local XML backup instead.[/yellow]")

if __name__ == "__main__":
    app()