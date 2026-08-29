import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import math
import random
from collections import deque
import os

# Define constants
FINGERTIP_IDS = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),      # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),      # Index
    (5, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),# Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17)                              # Palm base
]

def get_distance(a, b):
    return np.sqrt((a.x - b.x)**2 + (a.y - b.y)**2)

def detect_gesture(landmarks):
    """
    Detect pointing gesture based on index finger vs palm scale, 
    requiring index extended and middle folded to avoid false positives.
    """
    palm_dist = get_distance(landmarks[0], landmarks[5])
    
    # Finger extension thresholds
    index_extended = get_distance(landmarks[8], landmarks[5]) > palm_dist * 0.8
    middle_extended = get_distance(landmarks[12], landmarks[9]) > palm_dist * 0.8
    
    if index_extended and not middle_extended:
        dx = landmarks[8].x - landmarks[5].x
        dy = landmarks[8].y - landmarks[5].y
        
        abs_dx = abs(dx)
        abs_dy = abs(dy)
        
        ratio = 1.3
        if abs_dx > ratio * abs_dy:
            return "LEFT" if dx < 0 else "RIGHT"
        elif abs_dy > ratio * abs_dx:
            return "UP" if dy < 0 else "DOWN"
            
    return "NONE"

def draw_neon_text(img, text, org, font_scale, color, thickness=1):
    """Draw text with a thick neon glow backing and a sharp white core."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

def draw_hologram(frame, sprite, x, y, opacity=1.0, scale_x=1.0, scale_y=1.0, flip_h=False):
    """
    Draw the cat character with neon green outlines, a soft additive blur (bloom), 
    and a sharp white boundary line for the cyberpunk holographic effect.
    """
    if sprite is None or opacity <= 0:
        return
    
    h, w, _ = sprite.shape
    if flip_h:
        img = cv2.flip(sprite, 1)
    else:
        img = sprite.copy()
        
    new_w = int(w * scale_x)
    new_h = int(h * scale_y)
    if new_w <= 0 or new_h <= 0:
        return
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Placement math (x is horizontal center, y is ground line)
    x0 = int(x - new_w / 2)
    y0 = int(y - new_h)
    
    fh, fw, _ = frame.shape
    
    # Clip boundaries
    img_x0 = max(0, -x0)
    img_y0 = max(0, -y0)
    img_x1 = new_w - max(0, (x0 + new_w) - fw)
    img_y1 = new_h - max(0, (y0 + new_h) - fh)
    
    frame_x0 = max(0, x0)
    frame_y0 = max(0, y0)
    frame_x1 = min(fw, x0 + new_w)
    frame_y1 = min(fh, y0 + new_h)
    
    if (frame_x1 - frame_x0) <= 0 or (frame_y1 - frame_y0) <= 0:
        return
        
    crop_img = img[img_y0:img_y1, img_x0:img_x1].copy()
    crop_frame = frame[frame_y0:frame_y1, frame_x0:frame_x1]
    
    # Ensure solid black background is completely transparent in additive blend
    gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
    crop_img[gray < 15] = 0
    
    # Find outer shape contours
    mask = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY) > 15
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Render glowing outline
    glow_outline = np.zeros_like(crop_img)
    outline_color = (0, 255, 100)  # Neon electric green
    cv2.drawContours(glow_outline, contours, -1, outline_color, 4)
    glow_outline_blur = cv2.GaussianBlur(glow_outline, (9, 9), 0)
    
    # Blend outline into cat sprite
    crop_img_glow = cv2.addWeighted(crop_img, 1.0, glow_outline_blur, 1.3, 0)
    
    # Apply fade factor
    if opacity < 1.0:
        crop_img_glow = (crop_img_glow.astype(np.float32) * opacity).astype(np.uint8)
        
    # Gaussian blur for bloom effect
    blur_img = cv2.GaussianBlur(crop_img_glow, (15, 15), 0)
    final_cat_glow = cv2.addWeighted(crop_img_glow, 1.0, blur_img, 0.8, 0)
    
    # Add to screen
    frame[frame_y0:frame_y1, frame_x0:frame_x1] = cv2.add(crop_frame, final_cat_glow)
    
    # Draw sharp white border line
    if len(contours) > 0 and opacity > 0.5:
        translated_contours = []
        for cnt in contours:
            translated_cnt = cnt.copy()
            translated_cnt[:, 0, 0] += frame_x0 - img_x0
            translated_cnt[:, 0, 1] += frame_y0 - img_y0
            translated_contours.append(translated_cnt)
        cv2.drawContours(frame, translated_contours, -1, (255, 255, 255), 1, lineType=cv2.LINE_AA)

def update_and_draw_particles(frame, particles):
    """Update and render flying neon spark particles on the screen."""
    remaining = []
    glow_overlay = np.zeros_like(frame)
    for p in particles:
        p['x'] += p['vx']
        p['y'] += p['vy']
        p['life'] -= 0.04  # Particle duration (~25 frames)
        if p['life'] > 0:
            remaining.append(p)
            r = int(p['size'] * p['life'])
            if r > 0:
                c = (int(p['color'][0] * p['life']), 
                     int(p['color'][1] * p['life']), 
                     int(p['color'][2] * p['life']))
                # Draw glow on overlay
                cv2.circle(glow_overlay, (int(p['x']), int(p['y'])), r, c, -1)
                # Draw sharp core on main frame
                cv2.circle(frame, (int(p['x']), int(p['y'])), max(1, r // 2), (255, 255, 255), -1)
                
    if len(remaining) > 0:
        glow_overlay = cv2.GaussianBlur(glow_overlay, (9, 9), 0)
        cv2.add(frame, glow_overlay, dst=frame)
        
    return remaining

def draw_hud(frame, fps, num_hands, gesture, cat_state, cat_x, cat_y, cat_vx, cat_vy):
    """Draw a stylized, holographic science fiction HUD visor."""
    H, W, _ = frame.shape
    
    # Corner visor brackets
    bracket_color = (255, 255, 0) # Neon Cyan
    blen = 30
    thick = 2
    # Top-Left
    cv2.line(frame, (10, 10), (10 + blen, 10), bracket_color, thick)
    cv2.line(frame, (10, 10), (10, 10 + blen), bracket_color, thick)
    # Top-Right
    cv2.line(frame, (W - 10, 10), (W - 10 - blen, 10), bracket_color, thick)
    cv2.line(frame, (W - 10, 10), (W - 10, 10 + blen), bracket_color, thick)
    # Bottom-Left
    cv2.line(frame, (10, H - 10), (10 + blen, H - 10), bracket_color, thick)
    cv2.line(frame, (10, H - 10), (10, H - 10 - blen), bracket_color, thick)
    # Bottom-Right
    cv2.line(frame, (W - 10, H - 10), (W - 10 - blen, H - 10), bracket_color, thick)
    cv2.line(frame, (W - 10, H - 10), (W - 10, H - 10 - blen), bracket_color, thick)

    # Top border line
    cv2.line(frame, (10, 45), (W - 10, 45), (255, 255, 0), 1)
    
    # Visor Telemetry labels
    draw_neon_text(frame, "SYS_STATUS: ONLINE", (25, 30), 0.4, (0, 255, 100), 1)
    
    hands_text = f"HANDS: {num_hands}"
    hands_color = (0, 255, 100) if num_hands > 0 else (0, 0, 255)
    draw_neon_text(frame, hands_text, (W // 2 - 40, 30), 0.45, hands_color, 1)
    
    fps_text = f"FPS: {int(fps)}"
    draw_neon_text(frame, fps_text, (W - 110, 30), 0.4, (255, 255, 0), 1)
    
    # Left Telemetry Sidebar Panel
    sidebar_overlay = frame.copy()
    cv2.rectangle(sidebar_overlay, (20, 60), (230, 210), (0, 0, 0), -1)
    cv2.rectangle(sidebar_overlay, (20, 60), (230, 210), (255, 255, 0), 1)
    cv2.addWeighted(sidebar_overlay, 0.4, frame, 0.6, 0, dst=frame)
    
    # Panel Text Info
    draw_neon_text(frame, "TELEMETRY OVERLAY", (30, 80), 0.45, (255, 255, 0), 1)
    cv2.line(frame, (30, 90), (220, 90), (255, 255, 0), 1)
    
    gesture_text = f"GESTURE: {gesture}"
    gesture_color = (0, 255, 255) if gesture != "NONE" else (150, 150, 150)
    draw_neon_text(frame, gesture_text, (35, 115), 0.4, gesture_color, 1)
    
    state_text = f"COMPANION: {cat_state}"
    draw_neon_text(frame, state_text, (35, 140), 0.4, (180, 0, 255), 1)
    
    coords_text = f"X: {int(cat_x)} | Y: {int(cat_y)}"
    draw_neon_text(frame, coords_text, (35, 165), 0.4, (255, 255, 255), 1)
    
    vel_text = f"VX: {int(cat_vx)} | VY: {int(cat_vy)}"
    draw_neon_text(frame, vel_text, (35, 190), 0.4, (255, 255, 255), 1)

    # Render faint horizontal CRT scanlines
    frame[::4, :, :] = (frame[::4, :, :].astype(np.float32) * 0.92).astype(np.uint8)

def main():
    # 1. Load Sprite
    sprite_path = 'cyberpunk_cat.png'
    if not os.path.exists(sprite_path):
        print(f"Error: Sprite asset not found at {sprite_path}!")
        return
        
    raw_sprite = cv2.imread(sprite_path)
    if raw_sprite is None:
        print("Error: Could not load the cat sprite image.")
        return
        
    # Resize sprite to a manageable aspect-ratio aligned standard (height = 180)
    sh, sw, _ = raw_sprite.shape
    aspect = sw / sh
    target_h = 180
    target_w = int(target_h * aspect)
    cat_sprite = cv2.resize(raw_sprite, (target_w, target_h), interpolation=cv2.INTER_AREA)
    
    # 2. Setup Detector
    model_path = 'hand_landmarker.task'
    if not os.path.exists(model_path):
        print(f"Error: MediaPipe model not found at {model_path}!")
        return
        
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2
    )
    detector = vision.HandLandmarker.create_from_options(options)
    print("MediaPipe HandLandmarker loaded successfully.")
    
    # 3. Setup Video Stream
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Webcam could not be opened.")
        return
        
    # Setup state variables
    cat_x = None
    cat_y = None
    cat_vy = 0
    cat_vx = 0
    cat_state = 'IDLE'
    cat_facing_left = False
    cat_opacity = 0.0
    
    # Animation angles
    breathing_angle = 0.0
    walk_angle = 0.0
    
    # Motion trails for left and right hands
    left_hand_trails = {fid: deque(maxlen=15) for fid in FINGERTIP_IDS}
    right_hand_trails = {fid: deque(maxlen=15) for fid in FINGERTIP_IDS}
    
    # Floating spark particles
    particles = []
    
    # FPS and loops
    prev_time = time.time()
    fps = 0
    
    print("Starting video feed loop... Press 'ESC' or 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture image from camera.")
            break
            
        # Flip camera frame horizontally to act as a mirror
        frame = cv2.flip(frame, 1)
        H, W, _ = frame.shape
        ground_y = H - 30
        
        # Initialize cat position to center bottom if not set
        if cat_x is None:
            cat_x = W // 2
            cat_y = ground_y
            
        # Calculate FPS
        current_time = time.time()
        fps_dt = current_time - prev_time
        prev_time = current_time
        if fps_dt > 0:
            fps = 1.0 / fps_dt
            
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.time() * 1000)
        
        # Run inference
        result = detector.detect_for_video(mp_image, timestamp_ms)
        
        # Parse hand counts and positions
        num_hands = len(result.hand_landmarks) if result.hand_landmarks else 0
        detected_labels = []
        
        if num_hands > 0:
            for i in range(num_hands):
                try:
                    label = result.handedness[i][0].category_name
                except (IndexError, AttributeError):
                    label = "Left" if i == 0 else "Right"
                detected_labels.append(label)
                
        # State transitions based on number of hands detected
        current_gesture = "NONE"
        active_left = False
        active_right = False
        
        if num_hands == 1:
            # Case 1: Single hand detected -> Cyber-Cat mode
            # Smoothly fade in cat opacity
            cat_opacity = min(1.0, cat_opacity + 0.15)
            
            # Identify gesture of the hand
            landmarks = result.hand_landmarks[0]
            current_gesture = detect_gesture(landmarks)
            
            # Update cat physics on the ground or mid-air
            if cat_state == 'JUMP':
                cat_vy += 1.5  # Apply gravity
                cat_y += cat_vy
                
                # Drift left or right during jump
                if current_gesture == 'LEFT':
                    cat_vx = -5
                    cat_facing_left = True
                elif current_gesture == 'RIGHT':
                    cat_vx = 5
                    cat_facing_left = False
                else:
                    cat_vx = 0
                cat_x += cat_vx
                
                # Accelerate fall if pointing down
                if current_gesture == 'DOWN':
                    cat_vy += 2.5
                    
                # Landing check
                if cat_y >= ground_y:
                    cat_y = ground_y
                    cat_vy = 0
                    cat_state = 'IDLE'
            else:
                # Grounded state physics
                if current_gesture == 'LEFT':
                    cat_state = 'WALK_LEFT'
                    cat_vx = -8
                    cat_facing_left = True
                    cat_x += cat_vx
                elif current_gesture == 'RIGHT':
                    cat_state = 'WALK_RIGHT'
                    cat_vx = 8
                    cat_facing_left = False
                    cat_x += cat_vx
                elif current_gesture == 'UP':
                    cat_state = 'JUMP'
                    cat_vy = -23  # Jump force
                    cat_vx = 0
                elif current_gesture == 'DOWN':
                    cat_state = 'CROUCH'
                    cat_vx = 0
                else:
                    cat_state = 'IDLE'
                    cat_vx = 0
                    
            # Constrain position to screen boundaries
            cat_x = max(target_w // 2, min(W - target_w // 2, cat_x))
            
            # Decay skeletal trails
            for fid in FINGERTIP_IDS:
                if len(left_hand_trails[fid]) > 0: left_hand_trails[fid].popleft()
                if len(right_hand_trails[fid]) > 0: right_hand_trails[fid].popleft()
                
        elif num_hands == 2:
            # Case 2: Both hands detected -> Neon skeletal lines (no cat)
            # Smoothly fade out cat opacity
            cat_opacity = max(0.0, cat_opacity - 0.15)
            
            # Map landmarks to left and right deques
            for i in range(num_hands):
                landmarks = result.hand_landmarks[i]
                label = detected_labels[i]
                
                coords = {fid: (int(landmarks[fid].x * W), int(landmarks[fid].y * H)) for fid in FINGERTIP_IDS}
                
                if label == "Left":
                    active_left = True
                    for fid in FINGERTIP_IDS:
                        left_hand_trails[fid].append(coords[fid])
                else:
                    active_right = True
                    for fid in FINGERTIP_IDS:
                        right_hand_trails[fid].append(coords[fid])
                        
            # Emit spark particles from fingertips
            for i in range(num_hands):
                landmarks = result.hand_landmarks[i]
                label = detected_labels[i]
                p_color = (255, 255, 0) if label == "Left" else (180, 0, 255)
                
                for fid in FINGERTIP_IDS:
                    tx = int(landmarks[fid].x * W)
                    ty = int(landmarks[fid].y * H)
                    particles.append({
                        'x': tx,
                        'y': ty,
                        'vx': random.uniform(-1.8, 1.8),
                        'vy': random.uniform(-3.5, -1.2),
                        'color': p_color,
                        'size': random.randint(4, 7),
                        'life': 1.0
                    })
        else:
            # Case 3: No hands detected
            cat_opacity = max(0.0, cat_opacity - 0.15)
            
            # Decay skeletal trails
            for fid in FINGERTIP_IDS:
                if len(left_hand_trails[fid]) > 0: left_hand_trails[fid].popleft()
                if len(right_hand_trails[fid]) > 0: right_hand_trails[fid].popleft()
                
        # Clean trails that are not active
        if not active_left:
            for fid in FINGERTIP_IDS:
                if len(left_hand_trails[fid]) > 0: left_hand_trails[fid].popleft()
        if not active_right:
            for fid in FINGERTIP_IDS:
                if len(right_hand_trails[fid]) > 0: right_hand_trails[fid].popleft()
                
        # 4. Render Cat Hologram
        if cat_opacity > 0:
            scale_x, scale_y = 1.0, 1.0
            draw_y = cat_y
            
            if cat_state == 'IDLE':
                # Breath cycle
                breathing_angle += 0.08
                scale_y = 1.0 + 0.03 * math.sin(breathing_angle)
                scale_x = 1.0 - 0.015 * math.sin(breathing_angle)
            elif cat_state in ('WALK_LEFT', 'WALK_RIGHT'):
                # Walking bobbing
                walk_angle += 0.2
                scale_y = 1.0 + 0.04 * abs(math.sin(walk_angle))
                draw_y -= int(6 * abs(math.sin(walk_angle)))
            elif cat_state == 'CROUCH':
                # Squish
                scale_y = 0.65
                scale_x = 1.2
            elif cat_state == 'JUMP':
                # Mid-air stretch/squish
                if cat_vy < 0:
                    scale_y = 1.15
                    scale_x = 0.88
                else:
                    scale_y = 0.90
                    scale_x = 1.10
                    
            draw_hologram(frame, cat_sprite, cat_x, draw_y, 
                          opacity=cat_opacity, scale_x=scale_x, scale_y=scale_y, 
                          flip_h=cat_facing_left)
            
        # 5. Render Neon Skeleton (Only when 2 hands are detected)
        if num_hands == 2:
            glow_overlay = np.zeros_like(frame)
            
            # A: Render skeleton and trails into glow overlay
            for i in range(num_hands):
                landmarks = result.hand_landmarks[i]
                label = detected_labels[i]
                color = (255, 255, 0) if label == "Left" else (180, 0, 255)
                
                # Get joint pixel locations
                pts = [None] * 21
                for j in range(21):
                    pts[j] = (int(landmarks[j].x * W), int(landmarks[j].y * H))
                    
                # Draw thick joints for glow
                for pt in pts:
                    cv2.circle(glow_overlay, pt, 8, color, -1)
                    
                # Draw thick connections for glow
                for conn in HAND_CONNECTIONS:
                    cv2.line(glow_overlay, pts[conn[0]], pts[conn[1]], color, 5, lineType=cv2.LINE_AA)
                    
            # Draw fingertip trails in glow overlay
            for trails, color in [(left_hand_trails, (255, 255, 0)), (right_hand_trails, (180, 0, 255))]:
                for fid, points in trails.items():
                    if len(points) < 2:
                        continue
                    pts_list = list(points)
                    for j in range(len(pts_list) - 1):
                        p1 = pts_list[j]
                        p2 = pts_list[j+1]
                        alpha = (j + 1) / len(pts_list)
                        thickness = int(2 + 5 * alpha)
                        c = (int(color[0] * alpha), int(color[1] * alpha), int(color[2] * alpha))
                        cv2.line(glow_overlay, p1, p2, c, thickness, lineType=cv2.LINE_AA)
                        
            # Apply blur to glow overlay
            glow_overlay = cv2.GaussianBlur(glow_overlay, (13, 13), 0)
            # Combine to main frame
            cv2.add(frame, glow_overlay, dst=frame)
            
            # B: Draw sharp white cores directly on top of frame
            for i in range(num_hands):
                landmarks = result.hand_landmarks[i]
                label = detected_labels[i]
                light_color = (255, 255, 200) if label == "Left" else (255, 200, 255)
                
                pts = [None] * 21
                for j in range(21):
                    pts[j] = (int(landmarks[j].x * W), int(landmarks[j].y * H))
                    
                for pt in pts:
                    cv2.circle(frame, pt, 2, (255, 255, 255), -1)
                for conn in HAND_CONNECTIONS:
                    cv2.line(frame, pts[conn[0]], pts[conn[1]], light_color, 1, lineType=cv2.LINE_AA)
                    
            # Draw sharp white fingertip trails
            for trails, color in [(left_hand_trails, (255, 255, 0)), (right_hand_trails, (180, 0, 255))]:
                light_color = (255, 255, 200) if color == (255, 255, 0) else (255, 200, 255)
                for fid, points in trails.items():
                    if len(points) < 2:
                        continue
                    pts_list = list(points)
                    for j in range(len(pts_list) - 1):
                        p1 = pts_list[j]
                        p2 = pts_list[j+1]
                        alpha = (j + 1) / len(pts_list)
                        c = (int(light_color[0] * alpha), int(light_color[1] * alpha), int(light_color[2] * alpha))
                        cv2.line(frame, p1, p2, c, 1, lineType=cv2.LINE_AA)
                        
        # 6. Render Floating Particles (Sparks)
        particles = update_and_draw_particles(frame, particles)
        
        # 7. Render HUD Overlay
        draw_hud(frame, fps, num_hands, current_gesture, cat_state, 
                 cat_x, cat_y, cat_vx, cat_vy)
        
        # Display output window
        cv2.imshow('Cyberpunk AR HUD', frame)
        
        # Break loops on key inputs
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            break
            
    # Cleanup resource locks
    cap.release()
    cv2.destroyAllWindows()
    detector.close()

if __name__ == '__main__':
    main()
