@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set REPO_URL=https://github.com/menesulusoy/turkce-homograf-cozumleme.git

echo.
echo === Projeyi GitHub'a yukleme ===
echo Depo: %REPO_URL%
echo.
echo ONCE: github.com/new adresinde "turkce-homograf-cozumleme" adinda BOS bir depo olusturun
echo       (Public, README/.gitignore/lisans EKLEMEDEN). Hazirsa bir tusa basin.
pause >nul

where git >nul 2>nul
if errorlevel 1 (
    echo [HATA] Git kurulu degil. https://git-scm.com/download/win adresinden kurup bu dosyayi tekrar calistirin.
    pause
    exit /b 1
)

if not exist ".git" (
    git init
    git branch -M main
)

rem Git kimligi tanimli degilse bu depo icin tanimla
git config user.name >nul 2>nul || git config user.name "Murat Enes Ulusoy"
git config user.email >nul 2>nul || git config user.email "menesulusoy@users.noreply.github.com"

git remote get-url origin >nul 2>nul || git remote add origin %REPO_URL%

git add .
git commit -m "Türkçe homograf çözümleme ve seslendirme sistemi" || echo (Yeni degisiklik yok, mevcut commit gonderiliyor)
git push -u origin main
if errorlevel 1 (
    echo.
    echo [HATA] Gonderilemedi. Tarayicida GitHub girisi istendiyse giris yapip tekrar deneyin.
    pause
    exit /b 1
)

echo.
echo === TAMAM ===
echo Son adim: model dosyasini yukleyin.
echo   1) %REPO_URL:.git=%/releases/new adresini acin
echo   2) Tag: v2.0, Baslik: "Egitilmis model (v5)"
echo   3) "berturk_span_model_v5\model.safetensors" dosyasini sayfaya surukleyin ve "Publish release" deyin
echo.
start "" "%REPO_URL:.git=%/releases/new"
pause
