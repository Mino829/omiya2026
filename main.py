import sys
import cv2
import mediapipe as mp
import math
from pythonosc import udp_client

# --- 指数移動平均(EMA)フィルタのクラス ---
class EMAFilter:
    def __init__(self, alpha=0.3):
        self.alpha = alpha
        self.smoothed = None

    def update(self, val):
        if self.smoothed is None:
            self.smoothed = val
        else:
            
            self.smoothed = self.alpha * val + (1.0 - self.alpha) * self.smoothed
        return self.smoothed

def main() -> None:
    OSC_IP: str = "172.31.72.3" #送信先のiPアドレス
    OSC_PORT: int = 50000 #送信先と共通のポート

    client = udp_client.SimpleUDPClient(OSC_IP, OSC_PORT)
    mp_face_mesh = mp.solutions.face_mesh

    # フィルタのインスタンス化 (X, Y, Z それぞれ独立して持つ)
    # alpha値を下げる(0.1など)と滑らかになるが遅延が増える。上げる(0.8など)と機敏になる
    filter_x = EMAFilter(alpha=0.4)
    filter_y = EMAFilter(alpha=0.4)
    filter_z = EMAFilter(alpha=0.2) # 奥行きはブレやすいので少し強めにフィルタをかける

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.7, # 誤認識を防ぐため少し上げる
        min_tracking_confidence=0.7
    ) as face_mesh:
        
        cap = cv2.VideoCapture(0) #Webカメラを付けて動かすときは1に変更する
        if not cap.isOpened():
            print("エラー: カメラにアクセスできません。")
            sys.exit(1)

        # カメラの解像度とFPSを可能な限り高く要求する
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 60)

        print(f"OSC送信を開始します -> {OSC_IP}:{OSC_PORT}")

        try:
            while cap.isOpened():
                success, image = cap.read()
                if not success:
                    continue

                image = cv2.flip(image, 1)
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                image_rgb.flags.writeable = False
                results = face_mesh.process(image_rgb)
                image_rgb.flags.writeable = True

                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        
                        # 鼻の頭 (X, Y座標用)
                        nose = face_landmarks.landmark[1]
                        
                        # 左目(33)と右目(263)の座標を取得 (Z座標推測用)
                        left_eye = face_landmarks.landmark[33]
                        right_eye = face_landmarks.landmark[263]

                        # --- 座標の計算 ---
                        # X, Yは画面中心を 0.0、端を ±1.0 に正規化しておく (TD側での処理を減らすため)
                        raw_x = (nose.x - 0.5) * 2.0
                        raw_y = (nose.y - 0.5) * -2.0 # TDのY軸に合わせて上下反転しておく

                        # Zは両目の距離(ユークリッド距離)から推測
                        eye_distance = math.hypot(left_eye.x - right_eye.x, left_eye.y - right_eye.y)
                        # 距離の逆数をとり、適当なスケール係数をかける（環境に合わせて調整）
                        raw_z = (1.0 / (eye_distance + 0.001)) * 0.1 

                        # --- フィルタリング ---
                        smooth_x = filter_x.update(raw_x)
                        smooth_y = filter_y.update(raw_y)
                        smooth_z = filter_z.update(raw_z)

                        # TDへ送信
                        client.send_message("/head/pos", [smooth_x, smooth_y, smooth_z])

                        # デバッグ描画
                        h, w, _ = image.shape
                        cv2.circle(image, (int(nose.x * w), int(nose.y * h)), 8, (0, 255, 0), -1)

                cv2.imshow('Face Tracking Pro', image)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("終了しました。")

if __name__ == "__main__":
    main()