"""Choreographed multi-step interactive showcase scenarios for CorridorGuard.

Demonstrates step-by-step bidirectional operational behavior between the truck driver
and the fleet coordination team across cellular dead zones:
1. Dispatch -> Driver: External accident report arrives while truck is in a dead zone;
   dispatch pushes a 160-char 2G SMS that the driver tablet reads aloud via Turkish TTS.
2. Driver -> Dispatch: Driver encounters unexpected roadworks inside a dead zone, speaks
   hands-free, voice is transcribed & compressed into a 160-char SMS, and dispatch AI
   updates ETA + notifies the customer.
3. Smart Check-Call Suppression -> Overdue Detection: Normal dead-zone silence avoids
   unnecessary phone calls, then triggers immediately when the exit window is exceeded.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field

from corridor_guard.agent.check_call_agent import CheckCallAgent, CheckCallResult
from corridor_guard.agent.providers import ProviderConfig
from corridor_guard.comms.sms_codec import (
    AnomalySeverity,
    TelemetrySMSPacket,
    VehicleStatusCode,
    encode_sms,
)
from corridor_guard.ml.conformal_eta import ETAWindow
from corridor_guard.replay.live_session import LiveHazard


class ShowcaseStep(BaseModel):
    """One narrative act in a guided multi-step CorridorGuard showcase."""

    step_number: int
    short_label_tr: str
    short_label_en: str
    headline_tr: str
    headline_en: str
    corridor_km: float
    elapsed_deadzone_min: float = 0.0
    avoided_calls_count: int = 0
    triggered_calls_count: int = 0
    direction: Literal["system", "dispatch_to_driver", "driver_to_dispatch"] = "system"
    driver_behavior_tr: str
    driver_behavior_en: str
    dispatch_behavior_tr: str
    dispatch_behavior_en: str
    tts_voice_tr: str
    tts_voice_en: str
    sms_direction_label_tr: Optional[str] = None
    sms_packet: Optional[str] = None
    driver_transcript_for_ai: Optional[str] = None
    dispatch_alert_to_driver_tr: Optional[str] = None
    hazards: list[LiveHazard] = Field(default_factory=list)


class ShowcaseScenario(BaseModel):
    """A complete multi-step choreographed story playable automatically or step-by-step."""

    scenario_id: str
    badge_tr: str
    badge_en: str
    title_tr: str
    title_en: str
    subtitle_tr: str
    subtitle_en: str
    steps: list[ShowcaseStep]


def _make_sms(
    *,
    lat: float,
    lon: float,
    speed: float,
    status: VehicleStatusCode,
    severity: AnomalySeverity,
    note: str,
) -> str:
    return encode_sms(
        TelemetrySMSPacket(
            vehicle_id="34CG001",
            timestamp=datetime.now(timezone.utc),
            latitude=lat,
            longitude=lon,
            speed_kmh=speed,
            heading_deg=95.0,
            status=status,
            severity=severity,
            signal_bars=1,
            battery_pct=86,
            note=note,
        )
    )


def build_showcase_scenarios() -> dict[str, ShowcaseScenario]:
    """Construct the 3 interactive end-to-end showcase stories."""
    now = datetime.now(timezone.utc)

    # =========================================================================
    # SHOWCASE 1: Dispatch -> Driver (Accident ahead while truck is in dead zone)
    # =========================================================================
    sc1_sms_downlink = _make_sms(
        lat=40.739,
        lon=31.495,
        speed=70.0,
        status=VehicleStatusCode.ACCIDENT,
        severity=AnomalySeverity.CRITICAL,
        note="MERKEZ UYARI: km238 zincirleme kaza hiz 45 dusur",
    )
    sc1_sms_ack = _make_sms(
        lat=40.742,
        lon=31.520,
        speed=45.0,
        status=VehicleStatusCode.DEAD_ZONE,
        severity=AnomalySeverity.ADVISORY,
        note="SOFOR ONAY: Sesli uyari alindi hiz 45 km/s",
    )

    sc1 = ShowcaseScenario(
        scenario_id="dispatch_to_driver_accident",
        badge_tr="🎬 Gösteri 1 (Merkez ➔ Şoför)",
        badge_en="🎬 Demo 1 (Dispatch ➔ Driver)",
        title_tr="Kör Noktadaki Şoföre Kaza Uyarısı (SMS + Sesli Anons)",
        title_en="Accident Alert to Offline Driver (2G SMS + Voice Readout)",
        subtitle_tr="Merkeze ulaşan kaza ihbarının 4G çekmeyen tüneldeki şoföre SMS ve sesli uyarı ile iletilmesi",
        subtitle_en="Dispatch receives an accident report and alerts an offline driver via 2G SMS & spoken TTS",
        steps=[
            ShowcaseStep(
                step_number=1,
                short_label_tr="1. Tünele Yaklaşım",
                short_label_en="1. Approaching Tunnel",
                headline_tr="Kamyon 4G aktifken Bolu Dağı geçidine yaklaşıyor; harita önbelleğe alındı",
                headline_en="Truck approaches Bolu Pass on 4G; upcoming dead zones pre-cached",
                corridor_km=220.0,
                direction="system",
                driver_behavior_tr="🚛 Şoför 74 km/s hızla ilerliyor. Tablette '10 km sonra Bolu Tüneli kör bölgesi' ön bilgisi görünüyor.",
                driver_behavior_en="🚛 Driver cruising at 74 km/h. Tablet displays upcoming Bolu Tunnel dead-zone advisory.",
                dispatch_behavior_tr="🛰️ Kontrol ekibi canlı GPS akışını izliyor; önündeki 60 km risk paketi araca otomatik yüklendi.",
                dispatch_behavior_en="🛰️ Dispatch sees live 4G telemetry; 60 km corridor edge-cache synced to truck.",
                tts_voice_tr="Bilgilendirme: Bolu Dağı geçidine yaklaşıyorsunuz. Önünüzdeki kör bölge haritası cihaza indirildi.",
                tts_voice_en="Approaching Bolu Mountain pass. Offline corridor map cached.",
            ),
            ShowcaseStep(
                step_number=2,
                short_label_tr="2. Kör Bölgeye Giriş",
                short_label_en="2. Enters Dead Zone",
                headline_tr="Araç Bolu Tüneli kör bölgesine girdi — 4G internet koptu, 2G SMS kanalı beklemede",
                headline_en="Truck enters Bolu Tunnel dead zone — 4G drops, 2G SMS channel armed",
                corridor_km=230.0,
                elapsed_deadzone_min=4.0,
                avoided_calls_count=1,
                direction="system",
                driver_behavior_tr="📡 Tablette '4G Yok — Çevrimdışı Mod' rozeti yandı. Çevrimdışı navigasyon kesintisiz devam ediyor.",
                driver_behavior_en="📡 Tablet switches to Offline Mode seamlessly; offline navigation continues.",
                dispatch_behavior_tr="🛡️ Merkez ekranı aracı 'Bilinen Kör Bölgede' olarak işaretledi; çıkış süresi içinde olduğu için gereksiz arama yapılmıyor.",
                dispatch_behavior_en="🛡️ Dispatch marks truck in expected dead zone; false check-call suppressed.",
                tts_voice_tr="Hücresel veri bağlantısı kesildi. Acil durum iki ge esemes kanalı aktif.",
                tts_voice_en="Cellular data offline. Two-G emergency SMS channel armed.",
                hazards=[
                    LiveHazard(
                        hazard_id="SC1-DZ",
                        kind="signal_outage",
                        title_tr="Bolu Tüneli 4G Kör Bölgesi",
                        title_en="Bolu Tunnel 4G Dead Zone",
                        corridor_km=230.0,
                        radius_km=8.0,
                        latitude=40.738,
                        longitude=31.490,
                        severity="medium",
                        extra_silence_min=4.0,
                    )
                ],
            ),
            ShowcaseStep(
                step_number=3,
                short_label_tr="3. Merkeze Kaza İhbarı",
                short_label_en="3. Accident Reported",
                headline_tr="Karayollarından merkeze ihbar: Tünel çıkışının 8 km ilerisinde zincirleme kaza!",
                headline_en="Highway bulletin reaches dispatch: Multi-vehicle accident 8 km past tunnel exit!",
                corridor_km=231.0,
                elapsed_deadzone_min=5.0,
                avoided_calls_count=1,
                direction="dispatch_to_driver",
                driver_behavior_tr="🚛 Şoför henüz kör bölgede olduğu için standart navigasyon uygulamaları bu kazayı göremiyor!",
                driver_behavior_en="🚛 Standard online navigation apps cannot receive the live crash alert inside the dead zone.",
                dispatch_behavior_tr="🚨 Operatör haritada 238. km'deki kazayı görür görmez 'Kör Noktadaki Şoföre 2G Acil SMS Gönder' butonuna basıyor!",
                dispatch_behavior_en="🚨 Dispatcher spots crash at km 238 and triggers a 160-char 2G emergency SMS to the offline truck!",
                tts_voice_tr="Kontrol merkezine acil kaza ihbarı ulaştı. Kör noktadaki araca esemes uyarısı gönderiliyor.",
                tts_voice_en="Dispatch received crash alert ahead. Sending two-G SMS warning to truck.",
                sms_direction_label_tr="📲 Merkez ➔ Şoför (2G Acil Uyarı SMS’i Gönderildi)",
                sms_packet=sc1_sms_downlink,
                dispatch_alert_to_driver_tr="🚨 MERKEZ UYARISI: 7 km ileride (238. km) zincirleme kaza var! Hızınızı 45 km/s'ye düşürün, sağ şeritte kalın.",
                hazards=[
                    LiveHazard(
                        hazard_id="SC1-DZ",
                        kind="signal_outage",
                        title_tr="Bolu Tüneli 4G Kör Bölgesi",
                        title_en="Bolu Tunnel 4G Dead Zone",
                        corridor_km=230.0,
                        radius_km=8.0,
                        latitude=40.738,
                        longitude=31.490,
                        severity="medium",
                        extra_silence_min=5.0,
                    ),
                    LiveHazard(
                        hazard_id="SC1-ACC",
                        kind="accident",
                        title_tr="Tünel Çıkışı Zincirleme Kaza (238. km)",
                        title_en="Multi-Vehicle Accident Ahead (km 238)",
                        corridor_km=238.0,
                        radius_km=5.0,
                        latitude=40.744,
                        longitude=31.590,
                        severity="critical",
                        extra_delay_min=25.0,
                    ),
                ],
            ),
            ShowcaseStep(
                step_number=4,
                short_label_tr="4. Şoföre Sesli Anons",
                short_label_en="4. Spoken Cab Alert",
                headline_tr="160 karakterlik SMS kabin tabletine ulaştı ve şoföre otomatik sesli okundu!",
                headline_en="160-char SMS reaches cab tablet and is automatically read aloud to the driver!",
                corridor_km=233.0,
                elapsed_deadzone_min=7.0,
                avoided_calls_count=1,
                direction="dispatch_to_driver",
                driver_behavior_tr="🔊 Tablet SMS'i çözdü ve şoför gözünü yoldan ayırmadan sesli okudu: 'Dikkat! 5 km ileride zincirleme kaza var, hızınızı 45 km/s'ye düşürün!'",
                driver_behavior_en="🔊 Tablet decodes SMS and speaks aloud hands-free: 'Caution! Crash 5 km ahead, reduce speed to 45 km/h!'",
                dispatch_behavior_tr="📡 Merkez ekranında 'Uyarı SMS'i araca iletildi — Şoför onayı bekleniyor' durumu izleniyor.",
                dispatch_behavior_en="📡 Dispatch sees SMS delivery confirmation; awaiting driver speed reduction.",
                tts_voice_tr="Dikkat! Merkezden acil mesaj: Beş kilometre ileride zincirleme kaza var. Lütfen hızınızı kırk beş kilometreye düşürün ve sağ şeritte kalın.",
                tts_voice_en="Urgent message from dispatch: Accident five kilometers ahead. Reduce speed to forty-five kilometers per hour.",
                sms_direction_label_tr="📲 Şoför Tabletinde Çözülen Merkez SMS’i",
                sms_packet=sc1_sms_downlink,
                dispatch_alert_to_driver_tr="🔊 SESLİ OKUNDU: 5 km ileride zincirleme kaza var! Hızınızı 45 km/s'ye düşürün.",
                hazards=[
                    LiveHazard(
                        hazard_id="SC1-DZ",
                        kind="signal_outage",
                        title_tr="Bolu Tüneli 4G Kör Bölgesi",
                        title_en="Bolu Tunnel 4G Dead Zone",
                        corridor_km=230.0,
                        radius_km=8.0,
                        latitude=40.738,
                        longitude=31.490,
                        severity="medium",
                        extra_silence_min=7.0,
                    ),
                    LiveHazard(
                        hazard_id="SC1-ACC",
                        kind="accident",
                        title_tr="Tünel Çıkışı Zincirleme Kaza (238. km)",
                        title_en="Multi-Vehicle Accident Ahead (km 238)",
                        corridor_km=238.0,
                        radius_km=5.0,
                        latitude=40.744,
                        longitude=31.590,
                        severity="critical",
                        extra_delay_min=25.0,
                    ),
                ],
            ),
            ShowcaseStep(
                step_number=5,
                short_label_tr="5. Güvenli Geçiş & Onay",
                short_label_en="5. Safe Pass & Ack",
                headline_tr="Şoför hızını düşürüp onay verdi; merkez müşteriye proaktif gecikme bilgisini iletti",
                headline_en="Driver slows safely and acknowledges; dispatch sends proactive customer ETA update",
                corridor_km=236.0,
                elapsed_deadzone_min=9.0,
                avoided_calls_count=2,
                direction="driver_to_dispatch",
                driver_behavior_tr="✅ Şoför hızını güvenli şekilde düşürdü ve tek tuşla 'Uyarı alındı, kontrollü geçiyorum (+20 dk)' yanıtını döndü.",
                driver_behavior_en="✅ Driver slows down safely and taps 1-click SMS acknowledgment.",
                dispatch_behavior_tr="📩 Merkez onayı aldı; kaza tehlikesi büyümeden yönetildi ve müşteriye 'Bolu tüneli çıkışı trafik yoğunluğu nedeniyle ~20 dk gecikme' mesajı hazırlandı.",
                dispatch_behavior_en="📩 Dispatch receives acknowledgment and auto-drafts a 20-minute customer ETA notice.",
                tts_voice_tr="Şoför onayı merkeze ulaştı. Hız güvenli seviyede, varış tahmini güncellendi.",
                tts_voice_en="Driver acknowledgment received. Speed reduced safely and ETA updated.",
                sms_direction_label_tr="📤 Şoför ➔ Merkez (Onay SMS’i)",
                sms_packet=sc1_sms_ack,
                driver_transcript_for_ai="Bolu tüneli çıkışındaki kaza uyarısını aldım, hızı düşürdüm kontrollü geçiyoruz 20 dakika gecikme olur.",
            ),
        ],
    )

    # =========================================================================
    # SHOWCASE 2: Driver -> Dispatch (Driver speaks roadworks report -> SMS -> Dispatch)
    # =========================================================================
    sc2_voice_quote = "Gerede ilerisinde plansız yol çalışması var, iki şerit kapalı, yaklaşık 25 dakika gecikiriz."
    sc2_sms_uplink = _make_sms(
        lat=40.585,
        lon=32.180,
        speed=22.0,
        status=VehicleStatusCode.UNEXPECTED_STOP,
        severity=AnomalySeverity.WARNING,
        note="SES->SMS: Gerede yol calismasi 2 serit kapali +25dk",
    )

    sc2 = ShowcaseScenario(
        scenario_id="driver_voice_roadworks",
        badge_tr="🎬 Gösteri 2 (Şoför Sesi ➔ Merkez)",
        badge_en="🎬 Demo 2 (Driver Voice ➔ Dispatch)",
        title_tr="Yol Çalışmasını Sesle Bildirme (Ses ➔ Metin ➔ 160B SMS ➔ Merkez)",
        title_en="Hands-Free Voice Roadworks Report (Voice ➔ Text ➔ 160B SMS ➔ Dispatch)",
        subtitle_tr="4G olmayan yolda şoförün sesli konuşmasının metne dökülüp tek SMS ile merkeze ve müşteriye akması",
        subtitle_en="Offline driver speaks a roadworks update; speech converts to 160-char SMS and updates dispatch & customer",
        steps=[
            ShowcaseStep(
                step_number=1,
                short_label_tr="1. Kör Bölgede Çalışma",
                short_label_en="1. Roadworks in Dead Zone",
                headline_tr="Kamyon 19,5 km'lik Gerede–Kızılcahamam kör bölgesinde plansız yol çalışmasına denk geldi",
                headline_en="Truck hits unexpected roadworks inside a 19.5 km rural dead zone (no 4G)",
                corridor_km=332.0,
                elapsed_deadzone_min=8.0,
                avoided_calls_count=2,
                direction="system",
                driver_behavior_tr="🚧 İki şerit dubalarla kapatılmış, trafik 20 km/s'ye düştü. Bölgede 4G internet çekmiyor (236 kbps zayıf saha).",
                driver_behavior_en="🚧 Two lanes closed by cones, traffic slows to 20 km/h with no 4G internet.",
                dispatch_behavior_tr="🛰️ Merkez henüz bu anlık yol çalışmasını bilmiyor; araç kör bölgede göründüğü için bekliyor.",
                dispatch_behavior_en="🛰️ Dispatch is unaware of the unscheduled roadworks while truck is inside dead zone.",
                tts_voice_tr="Kör bölgede hız düşüşü algılandı. Durumu bildirmek için direksiyondan sesli komut verebilirsiniz.",
                tts_voice_en="Speed drop detected in dead zone. You may report status by voice.",
                hazards=[
                    LiveHazard(
                        hazard_id="SC2-RW",
                        kind="severe_weather",
                        title_tr="Plansız Yol Çalışması (2 Şerit Kapalı)",
                        title_en="Unscheduled Roadworks (2 Lanes Closed)",
                        corridor_km=333.0,
                        radius_km=6.0,
                        latitude=40.585,
                        longitude=32.180,
                        severity="high",
                        extra_delay_min=25.0,
                        weather_severity_override=0.0,
                    )
                ],
            ),
            ShowcaseStep(
                step_number=2,
                short_label_tr="2. Şoför Konuşur",
                short_label_en="2. Driver Speaks",
                headline_tr="Şoför telefonu eline almadan mikrofona konuşarak yol çalışmasını anlatıyor",
                headline_en="Driver speaks hands-free into cab microphone without touching the phone",
                corridor_km=333.0,
                elapsed_deadzone_min=9.0,
                avoided_calls_count=2,
                direction="driver_to_dispatch",
                driver_behavior_tr=f"🎙️ Şoför Konuşuyor: “{sc2_voice_quote}”",
                driver_behavior_en=f"🎙️ Driver Speaks: “{sc2_voice_quote}”",
                dispatch_behavior_tr="⏳ 4G internet olmadığı için ses dosyası doğrudan buluta yüklenemez — cihaz içi sıkıştırma devreye giriyor.",
                dispatch_behavior_en="⏳ Raw audio cannot upload without 4G — edge speech-to-SMS compression activates.",
                tts_voice_tr=sc2_voice_quote,
                tts_voice_en="Unscheduled roadworks past Gerede, two lanes closed, expecting twenty-five minutes delay.",
            ),
            ShowcaseStep(
                step_number=3,
                short_label_tr="3. Ses ➔ 160B SMS",
                short_label_en="3. Speech ➔ 160B SMS",
                headline_tr="Konuşma metne döküldü, konum ve hızla birlikte tek bir 160 karakterlik SMS’e sıkıştırıldı!",
                headline_en="Speech transcribed and packed with GPS + speed into a single <=160-char GSM-7 SMS!",
                corridor_km=334.0,
                elapsed_deadzone_min=10.0,
                avoided_calls_count=2,
                direction="driver_to_dispatch",
                driver_behavior_tr="📤 Tablet konuşmayı metne çevirdi, Türkçe karakterleri GSM-7 formatına uyarladı ve tek SMS olarak 2G şebekesinden gönderdi.",
                driver_behavior_en="📤 Tablet converts speech to text and transmits a single CRC-verified GSM-7 SMS over 2G.",
                dispatch_behavior_tr="📡 Merkez SMS ağ geçidine 160 baytın altında doğrulamalı telemetri paketi ulaştı!",
                dispatch_behavior_en="📡 Dispatch SMS gateway receives and verifies the compact telemetry packet.",
                tts_voice_tr="Sesli bildiriminiz metne çevrildi ve tek esemes paketi olarak merkeze iletildi.",
                tts_voice_en="Voice report transcribed and sent to dispatch via single SMS.",
                sms_direction_label_tr="📤 Şoför Sesi ➔ Metin ➔ 160 Karakterlik 2G SMS",
                sms_packet=sc2_sms_uplink,
            ),
            ShowcaseStep(
                step_number=4,
                short_label_tr="4. Merkez & Müşteri Raporu",
                short_label_en="4. AI Dispatch & Customer",
                headline_tr="Yapay zekâ olayı sınıflandırdı, Ankara varış saatini +25 dk güncelledi ve müşteriyi bilgilendirdi",
                headline_en="AI classifies roadworks, revises Ankara ETA by +25 min, and drafts customer notice",
                corridor_km=336.0,
                elapsed_deadzone_min=12.0,
                avoided_calls_count=3,
                direction="driver_to_dispatch",
                driver_behavior_tr="🚛 Şoför hiç telefon trafiğine girmeden güvenli şekilde çalışma sahasından çıkıyor.",
                driver_behavior_en="🚛 Driver clears roadworks zone safely with zero distracting phone calls.",
                dispatch_behavior_tr="🤖 AI motoru olayı 'TRAFİK / YOL ÇALIŞMASI (+25 dk)' olarak kaydetti, müşteri mesajını hazırladı ve arkadan gelen araçların navigasyonuna işledi!",
                dispatch_behavior_en="🤖 AI logs +25m roadworks delay, prepares customer notice, and warns trailing fleet trucks.",
                tts_voice_tr="Merkez bildiriminizi onayladı. Ankara varış tahmini yirmi beş dakika güncellendi.",
                tts_voice_en="Dispatch confirmed your report. Ankara arrival window updated by twenty-five minutes.",
                sms_direction_label_tr="✅ Merkezde Çözülen Ses Kaynaklı SMS",
                sms_packet=sc2_sms_uplink,
                driver_transcript_for_ai=sc2_voice_quote,
            ),
        ],
    )

    # =========================================================================
    # SHOWCASE 3: Normal Dead-Zone Suppression vs Overdue Auto-Detection
    # =========================================================================
    sc3_sms = _make_sms(
        lat=40.210,
        lon=32.510,
        speed=0.0,
        status=VehicleStatusCode.BREAKDOWN,
        severity=AnomalySeverity.CRITICAL,
        note="SURE ASIMI: Lastik basinc uyarisi kontrol +35dk",
    )

    sc3 = ShowcaseScenario(
        scenario_id="check_call_suppression_vs_overdue",
        badge_tr="🎬 Gösteri 3 (Akıllı Karar)",
        badge_en="🎬 Demo 3 (Smart Trigger)",
        title_tr="Gereksiz Aramayı Önleme vs. Gerçek Gecikmeyi Yakalama",
        title_en="False Check-Call Suppression vs. Overdue Delay Detection",
        subtitle_tr="Sistem normal kör bölgede şoförü hiç aramaz; yalnızca beklenen çıkış süresi aşılırsa devreye girer",
        subtitle_en="System suppresses false alarms during normal dead-zone transit and triggers only when exit is overdue",
        steps=[
            ShowcaseStep(
                step_number=1,
                short_label_tr="1. Normal Kör Bölge",
                short_label_en="1. Normal Dead Zone",
                headline_tr="12 dakikadır 4G yok ama araç bilinen 20 km'lik kör bölgede — Şoför aranmıyor!",
                headline_en="12 min offline inside known 20 km dead zone — Driver is NOT called!",
                corridor_km=375.0,
                elapsed_deadzone_min=12.0,
                avoided_calls_count=4,
                direction="system",
                driver_behavior_tr="🚛 Şoför dikkati dağılmadan rampayı tırmanıyor; gereksiz 'Neredesin?' telefonu çalmıyor.",
                driver_behavior_en="🚛 Driver climbs grade focused on the road without distracting check-call phone rings.",
                dispatch_behavior_tr="🛡️ Klasik sistem şimdiye kadar 4 kez alarm verirdi; CorridorGuard 'Çıkış penceresi içinde (%95 güven)' diyerek hepsini önledi.",
                dispatch_behavior_en="🛡️ CorridorGuard suppresses 4 false alarms because elapsed silence is within calibrated exit window.",
                tts_voice_tr="Bilinen kör bölgede normal seyir. Merkez tahmini çıkış sürenizi izliyor.",
                tts_voice_en="Normal transit inside known dead zone. Dispatch tracking calibrated exit window.",
            ),
            ShowcaseStep(
                step_number=2,
                short_label_tr="2. Çıkış Süresi Aşıldı!",
                short_label_en="2. Exit Overdue!",
                headline_tr="Beklenen çıkış süresi doldu ama sinyal hâlâ gelmedi — Otomatik Acil Protokol!",
                headline_en="Calibrated exit window exceeded — Automatic overdue protocol triggered!",
                corridor_km=380.0,
                elapsed_deadzone_min=55.0,
                avoided_calls_count=4,
                triggered_calls_count=1,
                direction="driver_to_dispatch",
                driver_behavior_tr="⚠️ Araç lastik basınç uyarısı nedeniyle emniyet şeridinde durdu; tablet otomatik 160 karakterlik durum SMS'i üretti.",
                driver_behavior_en="⚠️ Truck stopped on shoulder for tire pressure check; tablet sends automatic 160-char SMS.",
                dispatch_behavior_tr="🚨 Sadece gerçekten süre aşıldığında kırmızı alarm yandı ve 2G üzerinden gelen acil SMS merkeze düştü!",
                dispatch_behavior_en="🚨 Alert fires ONLY when truly overdue; 2G fallback SMS arrives at dispatch desk.",
                tts_voice_tr="Kör bölge çıkış süresi aşıldı. Acil durum paketi merkeze gönderildi.",
                tts_voice_en="Dead-zone exit window exceeded. Emergency SMS transmitted.",
                sms_direction_label_tr="🚨 Süre Aşımı Otomatik Acil SMS",
                sms_packet=sc3_sms,
                hazards=[
                    LiveHazard(
                        hazard_id="SC3-OD",
                        kind="deadzone_delay",
                        title_tr="Kör Bölge Çıkış Süresi Aşıldı (+35 dk)",
                        title_en="Dead-Zone Exit Overdue (+35 min)",
                        corridor_km=380.0,
                        radius_km=12.0,
                        latitude=40.210,
                        longitude=32.510,
                        severity="critical",
                        extra_silence_min=55.0,
                        extra_delay_min=35.0,
                    )
                ],
            ),
            ShowcaseStep(
                step_number=3,
                short_label_tr="3. Çözüm & Rapor",
                short_label_en="3. Resolution & Report",
                headline_tr="Şoför kontrolü tamamladı, güncel varış saati ve operasyon raporu oluşturuldu",
                headline_en="Driver completes check; revised ETA, customer update, and dispatch report ready",
                corridor_km=386.0,
                elapsed_deadzone_min=0.0,
                avoided_calls_count=4,
                triggered_calls_count=1,
                direction="driver_to_dispatch",
                driver_behavior_tr="🎙️ Şoför: 'Lastik basıncını kontrol ettim sorun yok, yola devam ediyorum 35 dakika gecikmeli varırım.'",
                driver_behavior_en="🎙️ Driver confirms tire check complete and resumes driving (+35 min).",
                dispatch_behavior_tr="📄 4 gereksiz arama önlendi, 1 gerçek gecikme yakalandı; müşteri mesajı ve indirilebilir sefer raporu hazır!",
                dispatch_behavior_en="📄 4 false calls avoided, 1 real delay caught; customer message and downloadable report ready.",
                tts_voice_tr="Yolculuk normale döndü. Ankara varış noktanıza yirmi dört kilometre kaldı.",
                tts_voice_en="Journey resumed normally. Twenty-four kilometers remaining to Ankara.",
                driver_transcript_for_ai="Lastik basınç uyarısı verdi, emniyet şeridinde kontrol ettim arıza yok yola çıktım 35 dakika gecikme olur.",
            ),
        ],
    )

    _ = now
    return {
        sc1.scenario_id: sc1,
        sc2.scenario_id: sc2,
        sc3.scenario_id: sc3,
    }


def evaluate_showcase_ai_step(
    transcript: str,
    *,
    provider_name: str = "demo",
    api_key: Optional[str] = None,
) -> CheckCallResult:
    """Run CheckCallAgent on a showcase step's driver transcript (falls back to Demo if offline)."""
    now = datetime.now(timezone.utc)
    base_win = ETAWindow(
        point_estimate_min=45.0,
        lower_min=35.0,
        upper_min=60.0,
        confidence_level=0.95,
        regime="dead_zone",
        reference_time_utc=now,
        earliest_eta_utc=now + timedelta(minutes=35),
        expected_eta_utc=now + timedelta(minutes=45),
        latest_eta_utc=now + timedelta(minutes=60),
    )
    try:
        agent = CheckCallAgent(
            provider_config=ProviderConfig(
                provider=provider_name,  # type: ignore[arg-type]
                api_key=api_key or None,
            )
        )
        return agent.process_driver_response(transcript, current_eta_window=base_win)
    except Exception:
        return CheckCallAgent(
            provider_config=ProviderConfig(provider="demo")
        ).process_driver_response(transcript, current_eta_window=base_win)
