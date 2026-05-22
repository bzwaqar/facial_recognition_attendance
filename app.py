import streamlit as st
import cv2
import numpy as np
import pandas as pd
import sqlite3
import os
import sys
import pickle
from datetime import datetime
import tempfile
from mtcnn import MTCNN
from tensorflow.keras.models import load_model
import time

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Set page config
st.set_page_config(
    page_title="Face Recognition Attendance System",
    page_icon="🎓",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2e86ab;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 15px;
        margin: 10px 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        border-radius: 5px;
        padding: 15px;
        margin: 10px 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 15px;
        margin: 10px 0;
    }
    .auto-capture {
        background-color: #fff3cd;
        border: 2px solid #ffc107;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
        text-align: center;
    }
    .student-card {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 12px;
        margin: 8px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

class FaceRecognitionSystem:
    def __init__(self):
        self.db_path = "database/attendance.db"
        self.csv_path = "database/attendance.csv"
        self.model_path = "models/face_recognition_model.h5"
        self.encodings_path = "models/face_encodings.pkl"
        self.image_size = (160, 160)
        
        # Initialize components
        self.detector = None
        self.model = None
        self.label_encoder = None
        self.init_database_schema()
        
    def init_database_schema(self):
        """Initialize database tables if they don't exist"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create attendance table if it doesn't exist
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS attendance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_name TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Check if columns exist, if not add them
            cursor.execute("PRAGMA table_info(attendance)")
            columns = [column[1] for column in cursor.fetchall()]
            
            # Add confidence column if it doesn't exist
            if 'confidence' not in columns:
                cursor.execute('ALTER TABLE attendance ADD COLUMN confidence REAL')
                st.info("✅ Added confidence column to database")
            
            # Add status column if it doesn't exist
            if 'status' not in columns:
                cursor.execute('ALTER TABLE attendance ADD COLUMN status TEXT DEFAULT "Present"')
                st.info("✅ Added status column to database")
            
            # Create index for better performance
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_student_date 
                ON attendance(student_name, DATE(timestamp))
            ''')
            
            conn.commit()
            conn.close()
            st.success("✅ Database schema initialized successfully!")
        except Exception as e:
            st.error(f"Database initialization error: {e}")
    
    def load_models(self):
        """Load face recognition models"""
        try:
            if self.detector is None:
                self.detector = MTCNN()
            
            if self.model is None and os.path.exists(self.model_path):
                self.model = load_model(self.model_path)
            
            if self.label_encoder is None and os.path.exists(self.encodings_path):
                with open(self.encodings_path, 'rb') as f:
                    encodings_data = pickle.load(f)
                self.label_encoder = encodings_data['label_encoder']
            
            return True
        except Exception as e:
            st.error(f"Error loading models: {e}")
            return False
    
    def init_database(self):
        """Initialize database connection"""
        os.makedirs("database", exist_ok=True)
        return sqlite3.connect(self.db_path)
    
    def get_attendance_data(self):
        """Get all attendance records"""
        try:
            conn = self.init_database()
            
            # Check which columns exist
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(attendance)")
            columns = [column[1] for column in cursor.fetchall()]
            
            # Build query based on available columns
            if 'confidence' in columns and 'status' in columns:
                query = """
                    SELECT student_name, timestamp, confidence, status
                    FROM attendance 
                    ORDER BY timestamp DESC
                """
            elif 'confidence' in columns:
                query = """
                    SELECT student_name, timestamp, confidence, 'Present' as status
                    FROM attendance 
                    ORDER BY timestamp DESC
                """
            elif 'status' in columns:
                query = """
                    SELECT student_name, timestamp, 0.0 as confidence, status
                    FROM attendance 
                    ORDER BY timestamp DESC
                """
            else:
                query = """
                    SELECT student_name, timestamp, 0.0 as confidence, 'Present' as status
                    FROM attendance 
                    ORDER BY timestamp DESC
                """
            
            df = pd.read_sql_query(query, conn)
            conn.close()
            return df
        except Exception as e:
            st.error(f"Error reading attendance data: {e}")
            return pd.DataFrame()
    
    def get_today_attendance(self):
        """Get today's attendance summary"""
        try:
            conn = self.init_database()
            query = """
                SELECT student_name, 
                       COUNT(*) as count,
                       MIN(timestamp) as first_seen,
                       MAX(timestamp) as last_seen
                FROM attendance 
                WHERE DATE(timestamp) = DATE('now')
                GROUP BY student_name
                ORDER BY last_seen DESC
            """
            df = pd.read_sql_query(query, conn)
            conn.close()
            return df
        except Exception as e:
            st.error(f"Error reading today's attendance: {e}")
            return pd.DataFrame()
    
    def get_recent_attendance(self, limit=10):
        """Get recent attendance records"""
        try:
            conn = self.init_database()
            # Check which columns exist
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(attendance)")
            columns = [column[1] for column in cursor.fetchall()]
            
            if 'confidence' in columns:
                query = """
                    SELECT student_name, timestamp, confidence
                    FROM attendance 
                    ORDER BY timestamp DESC
                    LIMIT ?
                """
            else:
                query = """
                    SELECT student_name, timestamp, 'N/A' as confidence
                    FROM attendance 
                    ORDER BY timestamp DESC
                    LIMIT ?
                """
            
            df = pd.read_sql_query(query, conn, params=(limit,))
            conn.close()
            return df
        except Exception as e:
            st.error(f"Error reading recent attendance: {e}")
            return pd.DataFrame()
    
    def reset_attendance_data(self):
        """Delete all attendance records and start fresh"""
        try:
            conn = self.init_database()
            cursor = conn.cursor()
            
            # Delete all records from attendance table
            cursor.execute('DELETE FROM attendance')
            conn.commit()
            conn.close()
            
            # Also delete the CSV file if it exists
            if os.path.exists(self.csv_path):
                os.remove(self.csv_path)
            
            return True, "✅ All attendance data has been reset successfully!"
        except Exception as e:
            return False, f"❌ Error resetting data: {e}"
    
    def reset_today_attendance(self):
        """Delete only today's attendance records"""
        try:
            conn = self.init_database()
            cursor = conn.cursor()
            
            # Delete only today's records
            cursor.execute('DELETE FROM attendance WHERE DATE(timestamp) = DATE("now")')
            conn.commit()
            conn.close()
            
            return True, "✅ Today's attendance data has been reset successfully!"
        except Exception as e:
            return False, f"❌ Error resetting today's data: {e}"
    
    def get_student_list(self):
        """Get list of registered students"""
        dataset_path = "dataset"
        if os.path.exists(dataset_path):
            students = [d for d in os.listdir(dataset_path) 
                       if os.path.isdir(os.path.join(dataset_path, d))]
            return students
        return []
    
    def mark_attendance(self, student_name, confidence=0.0):
        """Mark attendance in database"""
        try:
            conn = self.init_database()
            cursor = conn.cursor()
            
            # Check if already marked in the last 2 minutes (to prevent duplicates in same session)
            two_minutes_ago = (datetime.now().timestamp() - 120)
            cursor.execute('''
                SELECT * FROM attendance 
                WHERE student_name = ? AND timestamp > datetime(?, 'unixepoch')
            ''', (student_name, two_minutes_ago))
            
            if not cursor.fetchone():
                # Check which columns exist
                cursor.execute("PRAGMA table_info(attendance)")
                columns = [column[1] for column in cursor.fetchall()]
                
                if 'confidence' in columns:
                    # Mark attendance with confidence
                    cursor.execute('''
                        INSERT INTO attendance (student_name, confidence) VALUES (?, ?)
                    ''', (student_name, confidence))
                else:
                    # Mark attendance without confidence
                    cursor.execute('''
                        INSERT INTO attendance (student_name) VALUES (?)
                    ''', (student_name,))
                
                conn.commit()
                conn.close()
                return True, f"✅ Attendance marked for {student_name}"
            else:
                conn.close()
                return False, f"⏭️ Attendance already marked for {student_name} recently"
                
        except Exception as e:
            return False, f"❌ Error marking attendance: {e}"
    
    def auto_mark_attendance(self, student_name, confidence):
        """Automatically mark attendance for high-confidence detections"""
        if confidence > 0.85:  # Higher threshold for auto-marking
            return self.mark_attendance(student_name, confidence)
        return False, f"Confidence too low for auto-marking: {confidence:.2f}"
    
    def recognize_face(self, image):
        """Recognize face from image"""
        try:
            if self.model is None or self.label_encoder is None:
                return "Unknown", 0.0
            
            # Preprocess the face
            face_resized = cv2.resize(image, self.image_size)
            face_normalized = face_resized / 255.0
            face_expanded = np.expand_dims(face_normalized, axis=0)
            
            # Predict
            predictions = self.model.predict(face_expanded, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class]
            
            # Get student name
            student_name = self.label_encoder.inverse_transform([predicted_class])[0]
            
            return student_name, confidence
        except Exception as e:
            return "Unknown", 0.0
    
    def process_frame(self, frame):
        """Process a single frame for face recognition"""
        if self.detector is None:
            return frame, None, None
        
        # Convert to RGB for face detection
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        try:
            results = self.detector.detect_faces(rgb_frame)
        except:
            results = []
        
        recognized_student = None
        confidence = 0.0
        
        for result in results:
            x, y, width, height = result['box']
            
            # Ensure coordinates are positive
            x = max(0, x)
            y = max(0, y)
            
            # Extract face
            face = frame[y:y+height, x:x+width]
            
            # Only process if face is reasonably sized
            if face.shape[0] > 50 and face.shape[1] > 50:
                # Recognize face
                student_name, conf = self.recognize_face(face)
                
                # Draw rectangle and label
                if conf > 0.8:
                    color = (0, 255, 0)  # Green for high confidence
                    label = f"{student_name} ({conf:.2f})"
                    recognized_student = student_name
                    confidence = conf
                    
                    # Auto-mark attendance for high confidence detections
                    if conf > 0.9:
                        success, message = self.auto_mark_attendance(student_name, conf)
                        if success:
                            # Add visual indicator for auto-marked
                            cv2.putText(frame, "AUTO-MARKED", (x, y-30), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                else:
                    color = (0, 165, 255)  # Orange for low confidence
                    label = f"Unknown ({conf:.2f})"
                
                # Draw on frame
                cv2.rectangle(frame, (x, y), (x+width, y+height), color, 2)
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return frame, recognized_student, confidence

def main():
    st.markdown('<div class="main-header">🎓 Facial Recognition Attendance System</div>', 
                unsafe_allow_html=True)
    
    # Initialize system and session state
    if 'face_system' not in st.session_state:
        st.session_state.face_system = FaceRecognitionSystem()
        st.session_state.recognized_student = None
        st.session_state.attendance_messages = []
        st.session_state.mark_attendance_flag = False
        st.session_state.last_detected_student = None
        st.session_state.last_confidence = 0.0
        st.session_state.auto_marked_students = set()
    
    face_system = st.session_state.face_system
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📷 Live Camera", 
        "📊 Dashboard", 
        "👥 Manage Students", 
        "📈 Records"
    ])
    
    with tab1:
        st.markdown('<div class="sub-header">📷 Live Face Recognition</div>', 
                   unsafe_allow_html=True)
        
        # Load models
        if face_system.load_models():
            st.success("✅ Face recognition models loaded successfully!")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("### Camera Feed")
                st.info("""
                **Instructions:**
                1. Click 'Start Camera' below
                2. Allow camera access when prompted
                3. Position your face clearly in the camera
                4. System will automatically detect and save recognized students
                5. **Press 'Q' to manually capture attendance**
                6. **High-confidence detections (>0.9) are auto-saved**
                7. Green box = recognized, Orange box = unknown
                """)
                
                # Auto-capture option
                st.markdown('<div class="auto-capture">🎯 <b>Auto-Save Mode:</b> High-confidence detections are automatically saved to database</div>', 
                           unsafe_allow_html=True)
                
                # Camera control
                run_camera = st.checkbox("Start Camera", value=False, key="camera_checkbox")
                
                if run_camera:
                    # Initialize camera
                    cap = cv2.VideoCapture(0)
                    
                    # Create placeholders
                    video_placeholder = st.empty()
                    status_placeholder = st.empty()
                    message_placeholder = st.empty()
                    
                    # Camera loop
                    with status_placeholder.container():
                        st.info("🔴 Camera is running... Face detection active")
                        st.info("High-confidence detections are automatically saved to database")
                    
                    while run_camera:
                        ret, frame = cap.read()
                        if not ret:
                            st.error("❌ Cannot access camera")
                            break
                        
                        # Process frame
                        processed_frame, student, confidence = face_system.process_frame(frame)
                        
                        # Convert BGR to RGB for display
                        processed_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                        
                        # Display frame
                        video_placeholder.image(processed_frame_rgb, channels="RGB", use_container_width=True)
                        
                        # Update recognized student in session state
                        if student and student != "Unknown" and confidence > 0.8:
                            st.session_state.last_detected_student = student
                            st.session_state.last_confidence = confidence
                            
                            # Show detection status
                            with status_placeholder.container():
                                if confidence > 0.9:
                                    st.success(f"✅ **AUTO-SAVED**: {student} (Confidence: {confidence:.2f})")
                                    st.info("📊 Check Live Status for saved records")
                                else:
                                    st.success(f"✅ Detected: {student} (Confidence: {confidence:.2f})")
                                    st.info("🎯 Press 'Q' to manually save attendance")
                        else:
                            st.session_state.last_detected_student = None
                            st.session_state.last_confidence = 0.0
                            with status_placeholder.container():
                                st.warning("👤 No student detected or confidence too low")
                                st.info("📷 Position face clearly for detection")
                        
                        # Check for 'Q' key press (manual capture)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            if st.session_state.last_detected_student:
                                student_name = st.session_state.last_detected_student
                                confidence = st.session_state.last_confidence
                                success, message = face_system.mark_attendance(student_name, confidence)
                                st.session_state.attendance_messages.append(message)
                                
                                if success:
                                    with message_placeholder.container():
                                        st.success(f"✅ Manual Save: {message}")
                                        # Add visual feedback on the frame
                                        cv2.putText(processed_frame, "MANUALLY SAVED!", (50, 50), 
                                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                                        # Show the frame with confirmation
                                        processed_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                                        video_placeholder.image(processed_frame_rgb, channels="RGB", use_container_width=True)
                                    
                                    # Small delay to show confirmation
                                    time.sleep(2)
                                else:
                                    with message_placeholder.container():
                                        st.warning(f"ℹ️ {message}")
                            else:
                                with message_placeholder.container():
                                    st.error("❌ No student detected to save attendance!")
                        
                        # Small delay to reduce CPU usage
                        time.sleep(0.03)
                        
                        # Check if user wants to stop via checkbox
                        if not st.session_state.get("camera_checkbox", False):
                            break
                    
                    cap.release()
                    cv2.destroyAllWindows()
                    
                    # Show final status
                    with status_placeholder.container():
                        st.success("📷 Camera session ended")
                        st.info("📊 Check attendance records in the Live Status section")
                    
                else:
                    st.info("👆 Click 'Start Camera' to begin face recognition")
            
            with col2:
                st.markdown("### 📊 Live Status")
                
                # Show recent attendance (auto-refreshing)
                recent_df = face_system.get_recent_attendance(8)
                if not recent_df.empty:
                    st.subheader("🕒 Recent Attendance")
                    
                    for _, record in recent_df.iterrows():
                        time_str = pd.to_datetime(record['timestamp']).strftime('%H:%M:%S')
                        confidence = record.get('confidence', 'N/A')
                        
                        st.markdown(f"""
                        <div class="student-card">
                            <div style="display: flex; justify-content: between; align-items: center;">
                                <div>
                                    <strong>👤 {record['student_name']}</strong>
                                </div>
                                <div style="color: #666; font-size: 0.8em;">
                                    {time_str}
                                </div>
                            </div>
                            <div style="color: #28a745; font-size: 0.9em; margin-top: 5px;">
                                Confidence: {confidence}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("No recent attendance records")
                
                # Show today's summary
                today_df = face_system.get_today_attendance()
                if not today_df.empty:
                    st.subheader("📅 Today's Summary")
                    
                    total_students = len(today_df)
                    total_entries = today_df['count'].sum()
                    
                    col_stat1, col_stat2 = st.columns(2)
                    with col_stat1:
                        st.metric("Students Today", total_students)
                    with col_stat2:
                        st.metric("Total Entries", total_entries)
                    
                    for _, row in today_df.iterrows():
                        st.markdown(f"""
                        <div style="background-color: #e8f5e8; padding: 8px; border-radius: 5px; margin: 5px 0;">
                            <strong>{row['student_name']}</strong> 
                            - {row['count']} entries
                            <br><small>Last: {row['last_seen'][11:16]}</small>
                        </div>
                        """, unsafe_allow_html=True)
                
                # Quick actions
                st.markdown("---")
                col_btn1, col_btn2 = st.columns(2)
                with col_btn1:
                    if st.button("🔄 Refresh", key="refresh1", use_container_width=True):
                        st.rerun()
                with col_btn2:
                    if st.button("📊 Update Data", key="update_data", use_container_width=True):
                        st.rerun()
                
                # Reset buttons
                st.markdown("---")
                st.markdown("### 🔄 Reset Data")
                
                with st.expander("Reset Options (Careful!)"):
                    st.warning("⚠️ This will delete attendance data!")
                    
                    col_reset1, col_reset2 = st.columns(2)
                    
                    with col_reset1:
                        if st.button("🗑️ Reset Today", key="reset_today", use_container_width=True):
                            success, message = face_system.reset_today_attendance()
                            if success:
                                st.session_state.attendance_messages.clear()
                                st.success(message)
                                time.sleep(2)
                                st.rerun()
                            else:
                                st.error(message)
                    
                    with col_reset2:
                        if st.button("💥 Reset All", key="reset_all", use_container_width=True):
                            success, message = face_system.reset_attendance_data()
                            if success:
                                st.session_state.attendance_messages.clear()
                                st.success(message)
                                time.sleep(2)
                                st.rerun()
                            else:
                                st.error(message)
                    
        else:
            st.error("❌ Could not load face recognition models. Please train the system first.")
    
    with tab2:
        st.markdown('<div class="sub-header">📊 Dashboard</div>', 
                   unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("System Status")
            
            # Check model status
            model_status = "✅ Loaded" if face_system.model is not None else "❌ Not Loaded"
            detector_status = "✅ Loaded" if face_system.detector is not None else "❌ Not Loaded"
            
            st.metric("Face Detection Model", detector_status)
            st.metric("Recognition Model", model_status)
            st.metric("Registered Students", len(face_system.get_student_list()))
            
            # Today's stats
            today_df = face_system.get_today_attendance()
            if not today_df.empty:
                st.subheader("📈 Today's Statistics")
                st.metric("Students Present", len(today_df))
                st.metric("Total Scans", today_df['count'].sum())
            
        with col2:
            st.subheader("Quick Actions")
            
            if st.button("🔄 Reload Models", use_container_width=True, key="reload_models"):
                if face_system.load_models():
                    st.success("Models reloaded successfully!")
                else:
                    st.error("Failed to reload models!")
            
            if st.button("📊 Refresh Data", use_container_width=True, key="refresh_dashboard"):
                st.rerun()
            
            # Recent activity
            st.subheader("Recent Activity")
            recent_df = face_system.get_recent_attendance(5)
            if not recent_df.empty:
                for _, record in recent_df.iterrows():
                    time_str = pd.to_datetime(record['timestamp']).strftime('%H:%M')
                    st.write(f"• {record['student_name']} - {time_str}")
            else:
                st.info("No recent activity")
    
    with tab3:
        st.markdown('<div class="sub-header">👥 Manage Students</div>', 
                   unsafe_allow_html=True)
        
        st.info("To add new students, use the existing system:")
        st.code("""
# 1. Create folder in dataset/ with student name
# 2. Add student photos to the folder  
# 3. Update config.py - add student to STUDENTS list
# 4. Run training commands:
python src/face_detector.py
python src/face_encoder.py
python src/train_model.py
        """)
        
        # Show current students
        students = face_system.get_student_list()
        if students:
            st.subheader("Registered Students")
            for student in students:
                student_folder = f"dataset/{student}"
                image_count = len([f for f in os.listdir(student_folder) 
                                 if f.endswith(('.jpg', '.jpeg', '.png'))])
                st.write(f"• **{student}** - {image_count} images")
        else:
            st.info("No students registered yet.")
    
    with tab4:
        st.markdown('<div class="sub-header">📈 Attendance Records</div>', 
                   unsafe_allow_html=True)
        
        # Get all records
        df = face_system.get_attendance_data()
        
        if not df.empty:
            # Convert timestamp
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['date'] = df['timestamp'].dt.date
            df['time'] = df['timestamp'].dt.time
            
            # Statistics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Records", len(df))
            with col2:
                st.metric("Unique Students", df['student_name'].nunique())
            with col3:
                st.metric("Latest Entry", df['timestamp'].max().strftime('%H:%M'))
            
            # Data table
            st.subheader("All Records")
            # Check which columns exist in the dataframe
            display_columns = ['student_name', 'date', 'time']
            if 'confidence' in df.columns:
                display_columns.append('confidence')
            if 'status' in df.columns:
                display_columns.append('status')
            
            display_df = df[display_columns].copy()
            st.dataframe(display_df, use_container_width=True)
            
            # Download and Reset buttons
            col_dl, col_rs = st.columns(2)
            with col_dl:
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Full Report",
                    data=csv,
                    file_name=f"attendance_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="download_report"
                )
            
            with col_rs:
                if st.button("🗑️ Reset All Data", key="records_reset", use_container_width=True):
                    success, message = face_system.reset_attendance_data()
                    if success:
                        st.session_state.attendance_messages.clear()
                        st.success(message)
                        time.sleep(2)
                        st.rerun()
                    else:
                        st.error(message)
        else:
            st.info("No attendance records found.")
    
    # Footer
    st.markdown("---")
    st.markdown("**Facial Recognition Attendance System** • Built with Streamlit & OpenCV")

if __name__ == "__main__":
    main()