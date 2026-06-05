import os
import sys
import platform
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import librosa
import typer
import questionary
from rich.console import Console
from rich.panel import Panel
from rich.tree import Tree

# --- SILENCE DEPRECATION & AUDIOREAD WARNINGS ---
# Suppresses messy background terminal clutter to keep the UI clean for testers
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Force static-ffmpeg to register its binaries inside the environment execution path immediately
import static_ffmpeg
static_ffmpeg.add_paths()

app = typer.Typer(rich_markup_mode="rich")
console = Console()

# --- COMPILATION SAFE PATHING ---
# Guarantees that when compiled to a standalone executable, folders generate 
# directly relative to the .exe file rather than inside a temp AppData cache directory.
if getattr(sys, 'frozen', False):
    EXE_BASE_DIR = Path(sys.executable).parent
else:
    EXE_BASE_DIR = Path(__file__).parent

BASE_DIR = EXE_BASE_DIR / "EQ Wizard"
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"

SAMPLE_RATE = 44100

# Industry-standard target curves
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
    """Dynamically initializes the sandboxed working project folders on startup."""
    for folder in [BASE_DIR, INPUT_DIR, OUTPUT_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

def get_audacity_presets_path() -> Path:
    """Locates the native local Windows AppData Audacity configuration profile directory."""
    if platform.system() == "Windows":
        preset_path = Path(os.path.expandvars(r"%APPDATA%\audacity\Presets"))
        preset_path.mkdir(parents=True, exist_ok=True)
        return preset_path
    return None

def build_audacity_xml(frequencies, gains) -> str:
    """Generates the precise mathematical XML point structure parsed by Audacity."""
    root = ET.Element("filtercurve_en")
    for f, g in zip(frequencies, gains):
        ET.SubElement(root, "point", f=f"{float(f):.1f}", d=f"{float(g):.1f}")
    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ", level=0)
    return ET.tostring(root, encoding="utf-8").decode("utf-8")

def scan_workspace():
    """Scans raw file folders and prints the interactive directory mapping blueprint."""
    initialize_workspace()
    valid_extensions = ('.mp3', '.m4a', '.wav', '.flac')
    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_extensions)]
    
    # Dashboard Header Panel
    console.print(Panel(
        "[bold magenta]Wizard Workspace Initialized[/bold magenta] 🧙‍♂️✨\n"
        "Drop raw audio tracks into [yellow]EQ Wizard/input/[/yellow]\n"
        "Your Audacity XML curves will automatically generate in [green]EQ Wizard/output/[/green]",
        border_style="magenta"
    ))
    
    # Styled Tree Generation matching Blueprint specifications
    tree = Tree(f"📁 [bold magenta]EQ Wizard/[/bold magenta]")
    input_branch = tree.add(f"📥 [bold yellow]input/[/bold yellow] ({len(files)} tracks found)")
    tree.add("📤 [bold green]output/[/bold green]")
    
    if not files:
        input_branch.add("[bold red]Empty. Add single-voice tracks to continue.[/bold red]")
        console.print(tree)
        return None

    for file in files:
        file_path = INPUT_DIR / file
        size_mb = os.path.getsize(file_path) / (1024 * 1024)
        input_branch.add(f"📄 [green]{file}[/green] [dim]({size_mb:.1f} MB)[/dim]")
        
    console.print(tree)
    return files

@app.command()
def start(profile: str = typer.Option("podcast", help="Target processing optimization curve profile: podcast, restoration, brightness")):
    """
    EQ Wizard - Acoustic Optimization Pipeline Interface
    """
    files = scan_workspace()
    if not files:
        console.print("\n[yellow]💡 Standing by. Place an audio file in the input directory and re-run.[/yellow]\n")
        raise typer.Exit()
        
    console.print("\n[dim]ℹ Note: To ensure accurate wizardry, make sure tracks contain a single voice.[/dim]\n")
    
    # --- ARROW KEY SELECTION ENGINE ---
    chosen_file = questionary.select(
        "Select the track to process (Use Arrow Keys, press Enter):",
        choices=files
    ).ask()

    if not chosen_file:
        console.print("[bold red]No file selected. Halting Wizard.[/bold red]")
        raise typer.Exit()

    file_path = INPUT_DIR / chosen_file
    
    # --- STEP 1: LOAD & TIME SLICE ---
    with console.status("[bold magenta]Slicing timeline and verifying codecs...[/bold magenta]", spinner="bouncingBar"):
        total_duration = librosa.get_duration(path=str(file_path))
        
        # Slices 90 seconds evenly across the entire timeline array
        if total_duration > 90:
            intervals = np.linspace(0, total_duration - 9, num=10)
            segments = []
            for start_time in intervals:
                # Retains left channel only [0] to protect against unexpected phase cancellation issues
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
    with console.status("[bold magenta]Running vectorized FFT mapping (LTAS)...[/bold magenta]", spinner="bouncingBar"):
        # Isolates vocal envelopes using a 40 dB dynamic range gate threshold
        intervals = librosa.effects.split(audio_data, top_db=40, frame_length=2048, hop_length=512)
        
        if len(intervals) == 0:
            console.print("[bold red]Error: No active human speech detected in the track frames.[/bold red]")
            raise typer.Exit()
            
        voiced_frames = np.concatenate([audio_data[start:end] for start, end in intervals])
            
        stft = np.abs(librosa.stft(voiced_frames, n_fft=2048, hop_length=512))
        ltas = librosa.amplitude_to_db(np.mean(stft, axis=1), ref=np.max)
        fft_freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=2048)

    # --- STEP 4: DELTA MATCHING MATRIX ---
    target = TARGET_PROFILES[profile.lower()]
    target_freqs, target_gains = zip(*target)
    interp_target = np.interp(fft_freqs, target_freqs, target_gains)
    
    raw_delta = interp_target - ltas
    clamped_delta = np.clip(raw_delta, -9.0, 6.0) # Keeps gains strictly inside a -9.0 dB to +6.0 dB corridor
    smoothed_delta = np.convolve(clamped_delta, np.ones(15)/15, mode='same')

    export_freqs = [20, 50, 100, 200, 400, 800, 1500, 3000, 5000, 8000, 12000, 16000, 20000]
    export_gains = [float(np.interp(f, fft_freqs, smoothed_delta)) for f in export_freqs]

    # --- STEP 5: TWIN-EXPORT PRESENTATION ROUTING ---
    preset_title = f"Wizard_{profile.upper()}_{Path(chosen_file).stem}"
    xml_content = build_audacity_xml(export_freqs, export_gains)
    
    # Target 1: Local working backup archival output folder
    local_out_path = OUTPUT_DIR / f"{preset_title}.xml"
    local_out_path.write_text(xml_content, encoding="utf-8")
    
    # Target 2: Native AppData Windows Audacity profile directory injection
    audacity_folder = get_audacity_presets_path()
    injected_successfully = False
    if audacity_folder and audacity_folder.exists():
        audacity_out_path = audacity_folder / f"{preset_title}.txt"
        audacity_out_path.write_text(xml_content, encoding="utf-8")
        injected_successfully = True

    # --- POST-ANALYSIS GRAPH REPORT DASHBOARD ---
    console.print("\n[bold green]Success! Optimization Complete.[/bold green] 🎉")
    console.print(f"\n[bold]Output Profile Report ({profile.upper()}):[/bold]")
    
    # Renders the precise graphical text block matrix curves using █ characters
    for f, g in zip([100, 200, 3000, 7000], [export_gains[2], export_gains[3], export_gains[7], export_gains[9]]):
        bar_length = int(abs(g) * 2)
        bar = "█" * bar_length
        color = "green" if g >= 0 else "red"
        console.print(f"  {f:5d} Hz │ [{color}]{bar:<20}[/{color}] {g:+.1f} dB")

    console.print(f"\n📁 Local Backup saved: [cyan]{local_out_path}[/cyan]")
    if injected_successfully:
        console.print(f"⚡ [bold magenta]Direct Injection Successful![/bold magenta] Saved straight to Audacity menu presets as '{preset_title}'.")
        console.print(f"\n[bold magenta]🧙‍♂️ Wizard Tip:[/bold magenta] Open Audacity, navigate to [yellow]Effects -> Filter Curve EQ[/yellow], click [yellow]Manage -> Presets[/yellow], and your configuration will be ready to apply!")
    else:
        console.print(f"⚠️ [yellow]Could not link directly to Audacity system folder. Use the local XML backup instead.[/yellow]")

if __name__ == "__main__":
    app()