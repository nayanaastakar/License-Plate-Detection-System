import os
import sys
import time
import threading
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import web_app

DOCS_IMAGES = PROJECT_ROOT / "docs" / "images"
DOCS_IMAGES.mkdir(parents=True, exist_ok=True)

def start_server():
    web_app.app.run(host="127.0.0.1", port=5050, debug=False, use_reloader=False)

def capture_all():
    print("[1/5] Starting Flask backend in background thread...")
    server_thread = threading.Thread(target=start_server, daemon=True)
    server_thread.start()
    time.sleep(2)

    print("[2/5] Initializing Headless Chrome WebDriver...")
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC

    chrome_options = Options()
    chrome_options.add_argument("--headless=new")
    chrome_options.add_argument("--window-size=1920,1080")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    chrome_options.add_argument("--force-device-scale-factor=1.25")

    driver = webdriver.Chrome(options=chrome_options)
    driver.set_window_size(1920, 1080)
    wait = WebDriverWait(driver, 60)

    try:
        url = "http://127.0.0.1:5050"
        print(f"Navigating to {url}...")
        driver.get(url)
        time.sleep(1)

        # 1. Dashboard Overview
        print("Capturing 01-dashboard-overview.png...")
        driver.save_screenshot(str(DOCS_IMAGES / "01-dashboard-overview.png"))

        # 2. Image Detection Result
        print("Running Image Detection...")
        use_img_cb = driver.find_element(By.ID, "use-default-image")
        use_vid_cb = driver.find_element(By.ID, "use-default")
        
        if use_vid_cb.is_selected():
            use_vid_cb.click()
        if not use_img_cb.is_selected():
            use_img_cb.click()
            
        run_btn = driver.find_element(By.ID, "run-detection")
        run_btn.click()

        status_el = driver.find_element(By.ID, "status")
        wait.until(lambda d: "Complete" in status_el.text or "Error" in status_el.text)
        time.sleep(2)
        driver.execute_script("document.getElementById('results').scrollIntoView({behavior: 'instant', block: 'start'});")
        time.sleep(1)
        print("Capturing 02-image-detection-result.png...")
        driver.save_screenshot(str(DOCS_IMAGES / "02-image-detection-result.png"))

        # 3. Video Detection Result
        print("Running Video Detection...")
        driver.execute_script("window.scrollTo(0, 0);")
        time.sleep(1)
        
        if use_img_cb.is_selected():
            use_img_cb.click()
        if not use_vid_cb.is_selected():
            use_vid_cb.click()

        run_btn.click()
        # Video takes ~20-25 seconds to process all frames
        wait.until(lambda d: "Complete" in status_el.text or "Error" in status_el.text)
        time.sleep(2)
        driver.execute_script("document.getElementById('results').scrollIntoView({behavior: 'instant', block: 'start'});")
        time.sleep(1)
        print("Capturing 03-video-detection-result.png...")
        driver.save_screenshot(str(DOCS_IMAGES / "03-video-detection-result.png"))

        # 4. Real Time Camera Panel
        print("Navigating to Real Time Camera tab...")
        driver.execute_script("window.scrollTo(0, 0);")
        time.sleep(1)
        camera_tab = driver.find_element(By.ID, "camera-tab")
        camera_tab.click()
        time.sleep(1)
        print("Capturing 04-realtime-camera-panel.png...")
        driver.save_screenshot(str(DOCS_IMAGES / "04-realtime-camera-panel.png"))

        # 5. Upload Mode Configuration
        print("Returning to Upload Panel...")
        upload_tab = driver.find_element(By.ID, "upload-tab")
        upload_tab.click()
        time.sleep(1)
        print("Capturing 05-upload-configuration.png...")
        driver.save_screenshot(str(DOCS_IMAGES / "05-upload-configuration.png"))

        print("SUCCESS: All 5 application screenshots captured!")

    finally:
        driver.quit()

if __name__ == "__main__":
    capture_all()
