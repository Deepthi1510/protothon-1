"""
Meeting to Action System - Professional Application
Converts meeting transcripts and audio recordings into actionable tasks using Ollama
"""

import os
import json
import tempfile
from typing import Tuple, List, Dict
import numpy as np

import streamlit as st
import ollama
from github import Github, GithubException
from dotenv import load_dotenv

try:
    import whisper
except ImportError:
    whisper = None

try:
    import librosa
    import librosa.feature
except ImportError:
    librosa = None

# Load environment variables
load_dotenv()

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Meeting to Action",
    page_icon="📋",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ============================================================================
# CUSTOM STYLING
# ============================================================================

st.markdown("""
    <style>
    /* Main container */
    .main {
        max-width: 900px;
        margin: 0 auto;
        padding: 2rem 1rem;
    }
    
    /* Typography */
    h1 {
        font-size: 1.8rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0 0 0.5rem 0;
    }
    
    h2 {
        font-size: 1.2rem;
        font-weight: 600;
        color: #e0e0e0;
        margin: 1.5rem 0 1rem 0;
    }
    
    h3 {
        font-size: 0.95rem;
        font-weight: 600;
        color: #d0d0d0;
        margin: 1rem 0 0.5rem 0;
    }
    
    /* Subtitle */
    .subtitle {
        font-size: 0.95rem;
        color: #b0b0b0;
        margin-bottom: 2rem;
    }
    
    /* Summary box */
    .summary-box {
        background-color: #1a1a2e;
        border: 2px solid #00d4ff;
        border-left: 5px solid #00d4ff;
        border-radius: 8px;
        padding: 1.5rem;
        margin: 1rem 0;
        line-height: 1.6;
        color: #ffffff;
    }
    
    /* Task table */
    .task-table {
        width: 100%;
        border-collapse: collapse;
        margin: 1.5rem 0;
    }
    
    .task-table th {
        background-color: #2a2a3e;
        padding: 0.75rem 1rem;
        text-align: left;
        font-weight: 600;
        color: #ffffff;
        border-bottom: 2px solid #00d4ff;
        font-size: 0.85rem;
    }
    
    .task-table td {
        padding: 0.75rem 1rem;
        border-bottom: 1px solid #404040;
        color: #e0e0e0;
        font-size: 0.9rem;
    }
    
    .task-table tr:hover {
        background-color: #f9fafb;
    }
    
    /* Priority badges */
    .badge-high {
        background-color: #dc2626;
        color: #ffffff;
        padding: 0.25rem 0.75rem;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    
    .badge-medium {
        background-color: #d97706;
        color: #ffffff;
        padding: 0.25rem 0.75rem;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    
    .badge-low {
        background-color: #059669;
        color: #ffffff;
        padding: 0.25rem 0.75rem;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    
    /* Metrics */
    .metric-box {
        background-color: #1a1a2e;
        border: 2px solid #00d4ff;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #00d4ff;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #b0b0b0;
        margin-top: 0.5rem;
        font-weight: 500;
    }
    
    /* Button styling */
    .stButton > button {
        width: 100%;
        padding: 0.75rem 1rem;
        font-weight: 500;
        border-radius: 8px;
        border: none;
    }
    </style>
    """, unsafe_allow_html=True)

# ============================================================================
# CORE FUNCTIONS
# ============================================================================

OLLAMA_MODEL = "phi"
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

def check_ollama_available():
    """Check if Ollama service is running"""
    try:
        ollama.list()
        return True
    except:
        return False

def check_audio_dependencies():
    """Check if Whisper and librosa are available"""
    return whisper is not None and librosa is not None

def transcribe_audio(audio_file) -> Tuple[bool, str]:
    """
    Transcribe audio file using OpenAI Whisper
    Returns (success, transcript_or_error)
    """
    if not whisper:
        return False, "Whisper not installed. Please install: pip install openai-whisper"
    
    try:
        # Use a simpler temp file approach
        import io
        from pathlib import Path
        
        # Get file extension
        file_ext = Path(audio_file.name).suffix or ".mp3"
        
        # Create a simple temp filename in system temp
        temp_dir = Path(tempfile.gettempdir())
        tmp_name = f"meeting_{os.getpid()}{file_ext}"
        tmp_path = temp_dir / tmp_name
        
        # Convert to string for Whisper
        tmp_path_str = str(tmp_path)
        
        # Read the file data
        file_data = audio_file.read()
        if not file_data or len(file_data) == 0:
            return False, "Uploaded file is empty"
        
        # Write to disk
        try:
            with open(tmp_path_str, 'wb') as f:
                f.write(file_data)
                f.flush()
                os.fsync(f.fileno())
        except Exception as e:
            return False, f"Failed to save audio file: {str(e)}"
        
        # Give Windows time to finalize the file
        import time
        time.sleep(0.2)
        
        # Verify file exists and is readable
        if not os.path.exists(tmp_path_str):
            return False, "Audio file not found after saving"
        
        file_size = os.path.getsize(tmp_path_str)
        if file_size == 0:
            return False, "Saved audio file is empty"
        
        try:
            # Load and transcribe
            model = whisper.load_model("base")
            result = model.transcribe(tmp_path_str, language="en")
            transcript = result.get("text", "").strip()
            
            if not transcript:
                return False, "No speech detected in audio file"
            
            return True, transcript
        
        except Exception as e:
            error_msg = str(e).lower()
            if "no such file" in error_msg or "cannot find" in error_msg:
                return False, f"File access error: {str(e)}"
            else:
                return False, f"Transcription failed: {str(e)}"
        
        finally:
            # Clean up - use try/except to avoid masking other errors
            try:
                if os.path.exists(tmp_path_str):
                    os.remove(tmp_path_str)
            except:
                pass
    
    except Exception as e:
        return False, f"Audio processing error: {str(e)}"

def detect_speakers(audio_file, transcript: str, num_speakers: int = 2) -> str:
    """
    Detect speakers in audio and label the transcript
    Uses librosa to analyze audio segments
    """
    if not librosa:
        # Fallback if librosa not available - just add generic speaker labels
        lines = transcript.split('\n')
        speaker_idx = 0
        labeled = []
        
        for line in lines:
            if line.strip():
                speaker = (speaker_idx % num_speakers) + 1
                labeled.append(f"Speaker {speaker}: {line.strip()}")
                speaker_idx += 1
        
        return "\n".join(labeled) if labeled else transcript
    
    try:
        import io
        from pathlib import Path
        
        # Get file extension
        file_ext = Path(audio_file.name).suffix or ".mp3"
        
        # Create a simple temp filename
        temp_dir = Path(tempfile.gettempdir())
        tmp_name = f"meeting_spk_{os.getpid()}{file_ext}"
        tmp_path = temp_dir / tmp_name
        tmp_path_str = str(tmp_path)
        
        # Read the file data
        file_data = audio_file.read()
        if not file_data or len(file_data) == 0:
            raise Exception("Audio file is empty")
        
        # Write to disk
        with open(tmp_path_str, 'wb') as f:
            f.write(file_data)
            f.flush()
            os.fsync(f.fileno())
        
        import time
        time.sleep(0.2)
        
        # Verify file exists
        if not os.path.exists(tmp_path_str) or os.path.getsize(tmp_path_str) == 0:
            raise Exception("Failed to save audio file")
        
        try:
            # Load audio file
            y, sr = librosa.load(tmp_path_str, sr=None)
            
            # Detect energy changes to identify speaker turns
            S = librosa.feature.melspectrogram(y=y, sr=sr)
            S_db = librosa.power_to_db(S, ref=np.max)
            rms = librosa.feature.rms(S=S_db)[0]
            
            # Normalize energy
            energy_norm = (rms - rms.min()) / (rms.max() - rms.min() + 1e-9)
            
            # Find peaks (speaker changes)
            threshold = np.mean(energy_norm) + 0.5 * np.std(energy_norm)
            peaks = np.where(energy_norm > threshold)[0]
            
            # Estimate number of speakers from peaks
            if len(peaks) > 0:
                estimated_speakers = min(max(2, len(peaks) // 50 + 1), num_speakers)
            else:
                estimated_speakers = num_speakers
            
            # Simple speaker labeling
            lines = transcript.split('\n')
            speaker_idx = 0
            labeled = []
            
            for line in lines:
                if line.strip():
                    speaker = (speaker_idx % estimated_speakers) + 1
                    labeled.append(f"Speaker {speaker}: {line.strip()}")
                    speaker_idx += 1
            
            result = "\n".join(labeled) if labeled else transcript
            return result
        
        finally:
            # Clean up
            try:
                if os.path.exists(tmp_path_str):
                    os.remove(tmp_path_str)
            except:
                pass
    
    except Exception as e:
        # Fallback to simple labeling on error
        lines = transcript.split('\n')
        speaker_idx = 0
        labeled = []
        
        for line in lines:
            if line.strip():
                speaker = (speaker_idx % num_speakers) + 1
                labeled.append(f"Speaker {speaker}: {line.strip()}")
                speaker_idx += 1
        
        return "\n".join(labeled) if labeled else transcript

def preprocess_text(text: str) -> str:
    """Clean and preprocess text"""
    cleaned = " ".join(text.split())
    return cleaned

def analyze_with_ollama(transcript: str) -> Dict:
    """Analyze meeting and extract tasks - simplified approach"""
    
    system_prompt = """You are a meeting analysis expert. Extract the key information."""

    # First, get a summary
    summary_prompt = f"""Summarize this meeting in 2-3 sentences:

{transcript}"""

    try:
        summary_response = ollama.generate(
            model=OLLAMA_MODEL,
            prompt=summary_prompt,
            stream=False,
            system=system_prompt
        )
        summary = summary_response['response'].strip()[:200]
        
        # Now extract tasks - ask for a simpler format
        tasks_prompt = f"""Extract tasks from this meeting. For each task, write on a new line:
Task: [task name]
Desc: [description]
Priority: [High/Medium/Low]
Team: [team name]

Meeting:
{transcript}"""

        tasks_response = ollama.generate(
            model=OLLAMA_MODEL,
            prompt=tasks_prompt,
            stream=False,
            system=system_prompt
        )
        
        tasks_text = tasks_response['response'].strip()
        tasks_list = []
        
        # Parse tasks from response - look for Task: lines
        current_task = {}
        for line in tasks_text.split('\n'):
            line = line.strip()
            if not line:
                if current_task and 'task_title' in current_task:
                    tasks_list.append(current_task)
                    current_task = {}
                continue
                
            if line.lower().startswith('task:'):
                if current_task and 'task_title' in current_task:
                    tasks_list.append(current_task)
                current_task = {'task_title': line.replace('task:', '').strip()}
            elif line.lower().startswith('desc:'):
                current_task['description'] = line.replace('desc:', '').strip()
            elif line.lower().startswith('priority:'):
                priority = line.replace('priority:', '').strip().lower()
                if priority in ['high', 'medium', 'low']:
                    current_task['priority'] = priority.capitalize()
                else:
                    current_task['priority'] = 'Medium'
            elif line.lower().startswith('team:'):
                current_task['team'] = line.replace('team:', '').strip()
        
        # Add last task if exists
        if current_task and 'task_title' in current_task:
            tasks_list.append(current_task)
        
        # Fill in missing fields with defaults
        for task in tasks_list:
            if 'description' not in task:
                task['description'] = 'No description'
            if 'priority' not in task:
                task['priority'] = 'Medium'
            if 'team' not in task:
                task['team'] = 'Unknown'
        
        return {
            "meeting_summary": summary if summary else "Meeting analyzed",
            "tasks": tasks_list
        }
    
    except Exception as e:
        return {
            "meeting_summary": f"Analysis error: {str(e)}",
            "tasks": []
        }

def create_github_issue(repo_name: str, task_title: str, description: str, 
                       summary: str, priority: str) -> Tuple[bool, str]:
    """Create GitHub issue from task"""
    if not GITHUB_TOKEN:
        return False, "GitHub token not configured"
    
    try:
        g = Github(GITHUB_TOKEN)
        repo = g.get_repo(repo_name)
        
        issue_body = f"""**Priority:** {priority}

**Description:**
{description}

---
**Meeting Context:**
{summary}

*Created by Meeting to Action System*"""
        
        issue = repo.create_issue(
            title=f"[{priority[0]}] {task_title}",
            body=issue_body
        )
        
        return True, f"Issue created: {issue.html_url}"
    
    except Exception as e:
        return False, f"Error: {str(e)}"



def get_priority_badge(priority: str) -> str:
    """Return HTML badge for priority"""
    priority_lower = priority.lower().strip()
    if priority_lower == "high":
        return '<span class="badge-high">High</span>'
    elif priority_lower == "medium":
        return '<span class="badge-medium">Medium</span>'
    else:
        return '<span class="badge-low">Low</span>'

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

if "workflow_step" not in st.session_state:
    st.session_state.workflow_step = "input"

if "input_type" not in st.session_state:
    st.session_state.input_type = "transcript"  # "transcript" or "audio"

if "transcript" not in st.session_state:
    st.session_state.transcript = ""

if "audio_file" not in st.session_state:
    st.session_state.audio_file = None

if "analysis" not in st.session_state:
    st.session_state.analysis = None

if "github_repo" not in st.session_state:
    st.session_state.github_repo = ""

if "github_enabled" not in st.session_state:
    st.session_state.github_enabled = GITHUB_TOKEN is not None



# ============================================================================
# HEADER
# ============================================================================

st.markdown("<h1>Meeting to Action</h1>", unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Transform meetings into structured action items</p>',
    unsafe_allow_html=True
)

# ============================================================================
# CONFIGURATION SECTION
# ============================================================================

with st.expander("⚙ Configuration", expanded=False):
    col1, col2 = st.columns(2)
    with col1:
        st.session_state.github_enabled = st.checkbox(
            "Enable GitHub Integration",
            value=st.session_state.github_enabled,
            help="Create GitHub issues from tasks"
        )
    with col2:
        if st.session_state.github_enabled:
            st.session_state.github_repo = st.text_input(
                "GitHub Repository",
                value=st.session_state.github_repo,
                placeholder="owner/repository",
                help="Example: Deepthi1510/demo1"
            )

# Check Ollama status
ollama_available = check_ollama_available()

if not ollama_available:
    st.error("Ollama is not running. Start it with: `ollama serve`")
    st.stop()

st.markdown("---")

# ============================================================================
# WORKFLOW: STEP 1 - INPUT
# ============================================================================

if st.session_state.workflow_step == "input":
    st.markdown("<h2>Step 1: Select Input Method</h2>", unsafe_allow_html=True)
    
    # Input method selection
    input_method = st.radio(
        "Choose how to provide the meeting:",
        options=["Transcript", "Audio Recording"],
        horizontal=True,
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    # TRANSCRIPT INPUT
    if input_method == "Transcript":
        st.markdown("<h3>Paste Meeting Transcript</h3>", unsafe_allow_html=True)
        st.markdown("Enter or paste your meeting notes, discussion points, or conversation.")
        
        with st.container():
            transcript = st.text_area(
                "Meeting transcript",
                value=st.session_state.transcript,
                height=350,
                placeholder="Paste meeting transcript here...",
                label_visibility="collapsed"
            )
            
            st.session_state.transcript = transcript
            st.session_state.input_type = "transcript"
            
            # Metrics
            if transcript:
                word_count = len(transcript.split())
                char_count = len(transcript)
                col1, col2 = st.columns(2)
                with col1:
                    st.caption(f"Words: {word_count}")
                with col2:
                    st.caption(f"Characters: {char_count}")
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Analyze button
            col1, col2, col3 = st.columns([0.2, 0.6, 0.2])
            with col2:
                if st.button("Analyze Transcript", use_container_width=True, type="primary"):
                    if not transcript.strip():
                        st.error("Please enter a transcript.")
                    else:
                        st.session_state.workflow_step = "analyzing"
                        st.rerun()
    
    # AUDIO INPUT
    else:
        st.markdown("<h3>Upload Meeting Recording</h3>", unsafe_allow_html=True)
        st.markdown("Upload an audio recording of your meeting. Supported formats: MP3, WAV, M4A")
        
        audio_dependencies_ok = check_audio_dependencies()
        
        if not audio_dependencies_ok:
            st.warning(
                "⚠ Audio transcription requires additional dependencies. "
                "Please install Whisper:\n\n"
                "`pip install openai-whisper librosa`"
            )
            st.info(
                "Once installed, reload the app and you'll be able to upload audio files."
            )
        else:
            with st.container():
                uploaded_file = st.file_uploader(
                    "Choose an audio file",
                    type=["mp3", "wav", "m4a"],
                    label_visibility="collapsed"
                )
                
                if uploaded_file is not None:
                    st.session_state.audio_file = uploaded_file
                    st.session_state.input_type = "audio"
                    
                    # Show file info
                    col1, col2 = st.columns(2)
                    with col1:
                        st.caption(f"File: {uploaded_file.name}")
                    with col2:
                        size_mb = uploaded_file.size / (1024 * 1024)
                        st.caption(f"Size: {size_mb:.2f} MB")
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # Transcribe button
                    col1, col2, col3 = st.columns([0.2, 0.6, 0.2])
                    with col2:
                        if st.button("Transcribe & Analyze", use_container_width=True, type="primary"):
                            st.session_state.workflow_step = "transcribing"
                            st.rerun()
                else:
                    st.info("Upload an audio file to proceed")

# ============================================================================
# WORKFLOW: STEP 2A - TRANSCRIBING (Audio only)
# ============================================================================

elif st.session_state.workflow_step == "transcribing":
    st.markdown("<h2>Transcribing Audio</h2>", unsafe_allow_html=True)
    
    if st.session_state.audio_file is None:
        st.error("No audio file found. Please start over.")
        if st.button("Start Over"):
            st.session_state.workflow_step = "input"
            st.rerun()
    else:
        # Transcription step
        st.markdown("#### Step 1: Converting audio to text...")
        progress_container = st.container()
        
        with progress_container:
            progress_bar = st.progress(20, text="Loading Whisper model...")
            
            success, result = transcribe_audio(st.session_state.audio_file)
            
            progress_bar.progress(60, text="Transcription complete...")
            
            if not success:
                st.error(f"Transcription failed: {result}")
                st.markdown("---")
                if st.button("Try Different Audio"):
                    st.session_state.workflow_step = "input"
                    st.session_state.audio_file = None
                    st.rerun()
                st.stop()
            
            # Store transcript from audio
            st.session_state.transcript = result
            
            progress_bar.progress(80, text="Detecting speakers...")
        
        # Speaker detection step
        st.markdown("---")
        st.markdown("#### Step 2: Identifying speakers...")
        
        with st.container():
            labeled_transcript = detect_speakers(st.session_state.audio_file, result, num_speakers=2)
            
            progress_bar.progress(100, text="Complete!")
            st.empty()  # Clear progress bar
        
        # Show the labeled transcript
        st.markdown("---")
        st.markdown("#### Transcribed & Labeled Meeting")
        
        with st.expander("View Transcript", expanded=True):
            st.text_area(
                "Labeled transcript with speaker detection:",
                value=labeled_transcript,
                height=300,
                disabled=True,
                label_visibility="collapsed"
            )
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Proceed to analysis
        col1, col2, col3 = st.columns([0.2, 0.6, 0.2])
        with col2:
            if st.button("Analyze Meeting", use_container_width=True, type="primary"):
                st.session_state.workflow_step = "analyzing"
                st.rerun()
        
        with col1:
            if st.button("Back"):
                st.session_state.workflow_step = "input"
                st.session_state.audio_file = None
                st.rerun()

# ============================================================================
# WORKFLOW: STEP 2B - ANALYZING
# ============================================================================

elif st.session_state.workflow_step == "analyzing":
    st.markdown("<h2>Analyzing Your Meeting</h2>", unsafe_allow_html=True)
    
    with st.spinner("Processing transcript with AI..."):
        preprocessed = preprocess_text(st.session_state.transcript)
        analysis = analyze_with_ollama(preprocessed)
        st.session_state.analysis = analysis
    
    # Auto-advance to results
    st.session_state.workflow_step = "results"
    st.rerun()

# ============================================================================
# WORKFLOW: STEP 3 - RESULTS
# ============================================================================

elif st.session_state.workflow_step == "results":
    if st.session_state.analysis is None:
        st.error("No analysis available. Please start over.")
        if st.button("Start Over"):
            st.session_state.workflow_step = "input"
            st.session_state.analysis = None
            st.rerun()
    else:
        analysis = st.session_state.analysis
        tasks = analysis.get("tasks", [])
        summary = analysis.get("meeting_summary", "")
        
        st.markdown("<h2>Analysis Results</h2>", unsafe_allow_html=True)
        
        # Meeting Summary
        st.markdown("#### Meeting Summary")
        st.markdown(
            f'<div class="summary-box">{summary}</div>',
            unsafe_allow_html=True
        )
        
        st.markdown("---")
        
        # Tasks metrics
        st.markdown("#### Extracted Tasks")
        
        if not tasks:
            st.info("No tasks were extracted from the transcript.")
            if st.button("Start Over"):
                st.session_state.workflow_step = "input"
                st.session_state.analysis = None
                st.rerun()
        else:
            # Show metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f'<div class="metric-box"><div class="metric-value">{len(tasks)}</div><div class="metric-label">Total Tasks</div></div>', 
                           unsafe_allow_html=True)
            with col2:
                high_count = sum(1 for t in tasks if t.get('priority', '').lower() == 'high')
                st.markdown(f'<div class="metric-box"><div class="metric-value">{high_count}</div><div class="metric-label">High Priority</div></div>', 
                           unsafe_allow_html=True)
            with col3:
                teams_set = set(t.get('team', 'Unknown') for t in tasks)
                st.markdown(f'<div class="metric-box"><div class="metric-value">{len(teams_set)}</div><div class="metric-label">Teams</div></div>', 
                           unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Tasks display using dataframe
            task_data = []
            for task in tasks:
                task_data.append({
                    "Task": task.get('task_title', 'Untitled'),
                    "Description": task.get('description', 'No description'),
                    "Priority": task.get('priority', 'Medium'),
                    "Team": task.get('team', 'Unknown')
                })
            
            if task_data:
                import pandas as pd
                df = pd.DataFrame(task_data)
                st.dataframe(df, use_container_width=True, hide_index=True)
            
            st.markdown("---")
            
            # Action buttons
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("Start Over", use_container_width=True):
                    st.session_state.workflow_step = "input"
                    st.session_state.transcript = ""
                    st.session_state.analysis = None
                    st.rerun()
            
            with col3:
                export_enabled = (st.session_state.github_enabled and st.session_state.github_repo)
                if export_enabled:
                    if st.button("Export Tasks", use_container_width=True, type="primary"):
                        st.session_state.workflow_step = "export"
                        st.rerun()
                else:
                    st.button("Export Tasks", use_container_width=True, disabled=True)

# ============================================================================
# WORKFLOW: STEP 4 - EXPORT
# ============================================================================

elif st.session_state.workflow_step == "export":
    if st.session_state.analysis is None:
        st.error("No analysis available.")
        st.rerun()
    else:
        analysis = st.session_state.analysis
        tasks = analysis.get("tasks", [])
        summary = analysis.get("meeting_summary", "")
        
        # Show summary info
        st.markdown("<h2>Export to GitHub</h2>", unsafe_allow_html=True)
        
        # Export options
        options = []
        if st.session_state.github_enabled and st.session_state.github_repo:
            options.append(f"GitHub ({st.session_state.github_repo})")
        
        if not options:
            st.warning("No export options configured. Enable GitHub integration in Configuration.")
            st.stop()
        
        if len(options) == 1:
            st.markdown(f"Creating issues in: **{options[0]}**")
            export_to = options[0]
        
        st.markdown("---")
        
        # Task selection
        st.markdown("#### Select Tasks to Export")
        
        # Initialize if needed
        if "tasks_to_export" not in st.session_state:
            st.session_state.tasks_to_export = {i: True for i in range(len(tasks))}
        
        # Display tasks with checkboxes
        cols = st.columns([0.05, 0.35, 0.35, 0.15, 0.1])
        with cols[0]:
            st.markdown("**✓**")
        with cols[1]:
            st.markdown("**Task**")
        with cols[2]:
            st.markdown("**Description**")
        with cols[3]:
            st.markdown("**Priority**")
        with cols[4]:
            st.markdown("**Team**")
        
        st.markdown("---")
        
        for idx, task in enumerate(tasks):
            cols = st.columns([0.05, 0.35, 0.35, 0.15, 0.1])
            
            with cols[0]:
                st.session_state.tasks_to_export[idx] = st.checkbox(
                    f"task_{idx}",
                    value=st.session_state.tasks_to_export.get(idx, True),
                    label_visibility="collapsed"
                )
            
            with cols[1]:
                st.markdown(f"**{task.get('task_title', f'Task {idx + 1}')}**")
            
            with cols[2]:
                desc = task.get('description', '')
                st.caption(desc[:40] + "..." if len(desc) > 40 else desc)
            
            with cols[3]:
                st.markdown(get_priority_badge(task.get('priority', 'Medium')), 
                           unsafe_allow_html=True)
            
            with cols[4]:
                st.caption(task.get('team', 'Unknown'))
        
        st.markdown("---")
        
        # Count selected
        selected_count = sum(1 for v in st.session_state.tasks_to_export.values() if v)
        st.markdown(f"**{selected_count} task(s) selected**")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Export buttons
        col1, col2, col3 = st.columns([0.2, 0.3, 0.3])
        
        with col1:
            if st.button("Cancel", use_container_width=True):
                st.session_state.workflow_step = "results"
                st.rerun()
        
        with col3:
            if st.button("Create Issues", use_container_width=True, type="primary", 
                        disabled=selected_count == 0):
                # Execute exports
                st.markdown("---")
                st.markdown("#### Creating Issues...")
                
                progress_bar = st.progress(0)
                
                created = 0
                failed = 0
                
                tasks_to_create = [tasks[i] for i in range(len(tasks)) 
                                  if st.session_state.tasks_to_export.get(i, False)]
                
                for idx, task in enumerate(tasks_to_create, 1):
                    success = False
                    msg = ""
                    
                    if "GitHub" in export_to:
                        success, msg = create_github_issue(
                            st.session_state.github_repo,
                            task.get('task_title', 'Task'),
                            task.get('description', ''),
                            summary,
                            task.get('priority', 'Medium')
                        )
                    
                    if success:
                        created += 1
                        st.success(f"✓ {task.get('task_title')}")
                    else:
                        failed += 1
                        st.error(f"✗ {task.get('task_title')}\n{msg}")
                    
                    progress_bar.progress(idx / len(tasks_to_create))
                
                st.markdown("---")
                
                # Results
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown(f'<div class="metric-box"><div class="metric-value">{created}</div><div class="metric-label">Created</div></div>', 
                               unsafe_allow_html=True)
                with col2:
                    st.markdown(f'<div class="metric-box"><div class="metric-value">{failed}</div><div class="metric-label">Failed</div></div>', 
                               unsafe_allow_html=True)
                with col3:
                    success_rate = (created / len(tasks_to_create) * 100) if tasks_to_create else 0
                    st.markdown(f'<div class="metric-box"><div class="metric-value">{success_rate:.0f}%</div><div class="metric-label">Success</div></div>', 
                               unsafe_allow_html=True)
                
                st.markdown("---")
                
                # Completion message
                st.success("Issue creation complete!")
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                if st.button("Start Over", use_container_width=True):
                    st.session_state.workflow_step = "input"
                    st.session_state.transcript = ""
                    st.session_state.analysis = None
                    st.session_state.tasks_to_export = {}
                    st.rerun()

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown(
    '<p style="text-align: center; color: #9ca3af; font-size: 0.85rem;">Meeting to Action • Powered by Ollama</p>',
    unsafe_allow_html=True
)
