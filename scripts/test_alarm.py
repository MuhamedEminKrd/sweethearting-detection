import os
import cv2
import sys
import numpy as np
import time
from ultralytics import YOLO

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def calculate_angle(a, b, c):
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba == 0 or norm_bc == 0:
        return 0.0
    cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    return np.degrees(np.arccos(cosine_angle))

def point_in_poly_with_tolerance(pt, poly, tolerance=50.0):
    if len(poly) < 3:
        return False
    # measureDist=True returns distance from point to contour
    # distance is positive if inside, 0 if on edge, negative if outside
    dist = cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), True)
    return dist >= -tolerance

def select_polygon(frame, title, instruction):
    points = []
    window_name = f"{title} - Bitirmek icin ENTER"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 720)
    
    def draw_polygon(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
    
    cv2.setMouseCallback(window_name, draw_polygon)
    
    print(f"[BILGI] {instruction}")
    print("[BILGI] Seçimi bitirmek için ENTER veya SPACE tuşuna basın.")
    
    while True:
        display = frame.copy()
        if len(points) > 0:
            cv2.polylines(display, [np.array(points, np.int32)], isClosed=True, color=(0, 255, 0), thickness=2)
            for p in points:
                cv2.circle(display, p, 5, (0, 0, 255), -1)
                
        cv2.putText(display, f"{title} | Nokta Koymak Icin Tiklayin. Bitirmek Icin ENTER", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        cv2.imshow(window_name, display)
        key = cv2.waitKey(1) & 0xFF
        if key == 13 or key == 32: # ENTER or SPACE
            break
            
    cv2.destroyWindow(window_name)
    return np.array(points, np.int32)

def main():
    video_path = os.path.join(ROOT_DIR, "data", "deneme.mp4")
    pose_model_path = os.path.join(ROOT_DIR, "weights", "yolov8n-pose.pt")
    print(f"[BILGI] İskelet modeli yükleniyor ({pose_model_path})...")
    try:
        model = YOLO(pose_model_path)
    except Exception as e:
        print(f"[HATA] Model yüklenemedi: {e}")
        sys.exit(1)
        
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[HATA] Video açılamadı: {video_path}")
        sys.exit(1)

    # 1. KULLANICIYA KASA VE KASIYER BÖLGELERİNİ POLİGON OLARAK SEÇTİR
    ret, first_frame = cap.read()
    if not ret:
        print("[HATA] İlk kare okunamadı.")
        sys.exit(1)
        
    KASA_ZONE_POLY = select_polygon(first_frame, "1. KASA ALANI", "Kasa/Etkileşim bölgesini NOKTA NOKTA seçin.")
    if len(KASA_ZONE_POLY) < 3:
        print("[HATA] En az 3 nokta seçmelisiniz. Çıkılıyor.")
        sys.exit(1)

    KASIYER_ZONE_POLY = select_polygon(first_frame, "2. KASIYER ALANI", "Sadece Kasiyerin (Çalışanın) durduğu bölgeyi NOKTA NOKTA seçin.")
    if len(KASIYER_ZONE_POLY) < 3:
        print("[HATA] En az 3 nokta seçmelisiniz. Çıkılıyor.")
        sys.exit(1)

    # Durum (State) Takibi - KESIN COZUM (Toleranslı Poligon)
    state = {
        "kasa_visited": False,
        "kasa_time": 0.0,
        "alarm_active": False,
        "alarm_time": 0.0,
        "suspect_frames_count": 0
    }


    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    output_video_path = os.path.join(ROOT_DIR, "data", "alarm_test_output.mp4")
    out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    show_ui = len(sys.argv) == 1
    if show_ui:
        cv2.namedWindow("Sweethearting Alarm Testi", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Sweethearting Alarm Testi", 960, 720)

    print("[BILGI] Analiz başladı... (50 Piksel Toleranslı Kasa Alanı + Kasiyer Filtresi + Sadece Sol Kol)")

    while True:
        success, frame = cap.read()
        if not success:
            break
        
        current_time = time.time()
        results = model(frame, conf=0.3, verbose=False)

        # Alarm kapanma süresi (4 saniye)
        if state["alarm_active"] and current_time - state["alarm_time"] > 4.0:
            state["alarm_active"] = False

        # Kasada bekleme zaman aşımı (5 saniye içinde cebe gitmezse sıfırla)
        if state["kasa_visited"] and current_time - state["kasa_time"] > 5.0:
            state["kasa_visited"] = False

        # Kasa Bölgesini Çiz (Kırmızı)
        cv2.polylines(frame, [KASA_ZONE_POLY], isClosed=True, color=(0, 0, 255), thickness=2)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [KASA_ZONE_POLY], (0, 0, 255))
        cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
        M_kasa = cv2.moments(KASA_ZONE_POLY)
        if M_kasa["m00"] != 0:
            cX = int(M_kasa["m10"] / M_kasa["m00"])
            cY = int(M_kasa["m01"] / M_kasa["m00"])
            cv2.putText(frame, "KASA ALANI", (cX - 50, cY), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Kasiyer Bölgesini Çiz (Mavi)
        cv2.polylines(frame, [KASIYER_ZONE_POLY], isClosed=True, color=(255, 0, 0), thickness=2)
        overlay2 = frame.copy()
        cv2.fillPoly(overlay2, [KASIYER_ZONE_POLY], (255, 0, 0))
        cv2.addWeighted(overlay2, 0.1, frame, 0.9, 0, frame)
        M_kasiyer = cv2.moments(KASIYER_ZONE_POLY)
        if M_kasiyer["m00"] != 0:
            cX2 = int(M_kasiyer["m10"] / M_kasiyer["m00"])
            cY2 = int(M_kasiyer["m01"] / M_kasiyer["m00"])
            cv2.putText(frame, "KASIYER ALANI", (cX2 - 60, cY2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        debug_text = []
        is_cashier_found = False

        if results and len(results[0].keypoints) > 0:
            # Ekrandaki tüm kişileri (iskeletleri) dön
            for kpts_group in results[0].keypoints.data:
                kpts = kpts_group.cpu().numpy()
                
                # SADECE SOL KOL KONTROLÜ (5: Omuz, 7: Dirsek, 9: Bilek)
                if kpts[5][2] > 0.5 and kpts[7][2] > 0.5 and kpts[9][2] > 0.5:
                    p_sh = (int(kpts[5][0]), int(kpts[5][1]))
                    
                    # 1. KİŞİ FİLTRELEME: Omuz, Kasiyer Alanında mı? (20 piksel toleransla)
                    if not point_in_poly_with_tolerance(p_sh, KASIYER_ZONE_POLY, tolerance=20.0):
                        continue # Bu kişi kasiyer alanında değil, müşteridir. Atla!
                    
                    is_cashier_found = True
                    p_el = (int(kpts[7][0]), int(kpts[7][1]))
                    p_wr = (int(kpts[9][0]), int(kpts[9][1]))


                    # Kolu çiz
                    cv2.line(frame, p_sh, p_el, (0, 255, 255), 3)
                    cv2.line(frame, p_el, p_wr, (0, 255, 255), 3)
                    cv2.circle(frame, p_sh, 6, (0, 200, 255), -1)
                    cv2.circle(frame, p_el, 6, (0, 255, 255), -1)
                    cv2.circle(frame, p_wr, 6, (0, 255, 0), -1)
                    
                    angle = calculate_angle(p_sh, p_el, p_wr)
                    cv2.putText(frame, f"Aci: {int(angle)} deg", (p_el[0] + 15, p_el[1]), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                    # KİNEMATİK DURUM 1: Kasaya Girdi Mi? (50 Piksel Esneklik İle!)
                    is_wrist_at_kasa = point_in_poly_with_tolerance(p_wr, KASA_ZONE_POLY, tolerance=50.0)
                    if is_wrist_at_kasa:
                        state["kasa_visited"] = True
                        state["kasa_time"] = current_time

                    # KİNEMATİK DURUM 2: Kasa Ziyareti sonrası kol bükülüp cebe indi mi?
                    is_wrist_down = p_wr[1] > (p_sh[1] + 30) # Bilek omuzdan aşağıda
                    is_arm_bent = angle < 86.0 # Dirsek büküldü (Kullanıcının belirlediği açı)
                    
                    # YENİ KURAL (Kullanıcı Önerisi): Omuz ile Bilek arasındaki mesafe.
                    # Kasaya uzanan el omuzdan uzaklaşır, cebe giden el omuza (vücuda) yakın kalır.
                    wrist_shoulder_dist = int(np.linalg.norm(np.array(p_sh) - np.array(p_wr)))
                    is_hand_close_to_body = wrist_shoulder_dist < 90 # Elin vücuda yakınlık sınırı (Gerekirse ayarlanabilir)

                    debug_text.append(f"Kasaya Uzandi Mi: {state['kasa_visited']}")
                    debug_text.append(f"Aci < 86.0: {is_arm_bent} ({int(angle)})")
                    debug_text.append(f"Bilek Asagida: {is_wrist_down}")
                    debug_text.append(f"Omuz-Bilek Mesafesi: {wrist_shoulder_dist} (< 90: {is_hand_close_to_body})")

                    if state["kasa_visited"] and not state["alarm_active"]:
                        # Cebe atma kuralı: Bilek aşağıda + Kol bükülü + El vücuda yakın
                        if is_wrist_down and is_arm_bent and is_hand_close_to_body:
                            state["suspect_frames_count"] += 1
                            if state["suspect_frames_count"] >= 5: # En az 5 kare sürmeli
                                state["alarm_active"] = True
                                state["alarm_time"] = current_time
                                state["kasa_visited"] = False # Olay gerçekleşti, sıfırla
                                state["suspect_frames_count"] = 0
                        else:
                            state["suspect_frames_count"] = 0
                            
                    # Kasiyeri bulduğumuz için diğer kişileri aramaya gerek yok
                    break

        if not is_cashier_found:
             debug_text.append("Kasiyer Alaninda Kimse Yok!")


        # Ekrana Debug Bilgilerini Yazdır
        y_offset = 70
        for text in debug_text:
            cv2.putText(frame, text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            y_offset += 25

        # Durum Başlığı
        status_text = "DURUM: KASAYA UZANILDI -> CEBE GITMESI BEKLENIYOR" if state["kasa_visited"] else "DURUM: BEKLENIYOR"
        color = (0, 165, 255) if state["kasa_visited"] else (0, 255, 0)
        cv2.putText(frame, status_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if state["alarm_active"]:
            cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 15)
            cv2.putText(frame, "!!! SUPHELI HAREKET: PARA CEBE ATILDI !!!", (w//2 - 350, h//2), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 4)

        out.write(frame)
        if show_ui:
            cv2.imshow("Sweethearting Alarm Testi", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    out.release()
    if show_ui:
        cv2.destroyAllWindows()
    print("[BILGI] Test bitti. Cikti dosyasi: alarm_test_output.mp4")

if __name__ == "__main__":
    main()
