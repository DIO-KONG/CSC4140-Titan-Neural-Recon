import type {
  CasMode,
  CockpitVariant,
  ControlMode,
  GameStateMsg,
  HealthPayload,
  LevelSummary,
  LightingMode,
  MapUpdateMsg,
} from '../protocol.ts';

export interface HudActions {
  onConnectUrl: (url: string) => void;
  onToggleMode: () => void;
  onToggleCas: () => void;
  onToggleCockpit: () => void;
  onCycleChassis: () => void;
  onCycleLighting: () => void;
  onTriggerScan: () => void;
  onReset: () => void;
  onDeployLevel: (level: LevelSummary, chassis: CockpitVariant) => void;
  onFreeRoam: () => void;
}

const COMPASS_PX_PER_15DEG = 30; // 2 px per degree
const COMPASS_LABELS: Record<number, string> = {
  0: 'N',
  45: 'NE',
  90: 'E',
  135: 'SE',
  180: 'S',
  225: 'SW',
  270: 'W',
  315: 'NW',
};

export class HUDController {
  private readonly elStatus: HTMLElement;
  private readonly elHealth: HTMLElement;
  private readonly elLinkDot: HTMLElement;
  private readonly elPillFps: HTMLElement;
  private readonly elPillNfps: HTMLElement;
  private readonly elPillChunk: HTMLElement;
  private readonly elPillBuf: HTMLElement;
  private readonly elPillRisk: HTMLElement;
  private readonly elDrawer: HTMLElement;

  private readonly elRenderFps: HTMLElement;
  private readonly elNeuralFps: HTMLElement;
  private readonly elChunkMs: HTMLElement;
  private readonly elBuffer: HTMLElement;
  private readonly elLinkRtt: HTMLElement;
  private readonly elAck: HTMLElement;
  private readonly elFrameGap: HTMLElement;
  private readonly elStreamBw: HTMLElement;
  private readonly elKeys: HTMLElement;
  private readonly elReconPts: HTMLElement;
  private readonly elReconDist: HTMLElement;
  private readonly elRiskFill: HTMLElement;
  private readonly elRiskVal: HTMLElement;
  private readonly elModelName: HTMLElement;

  private readonly elCompassTrack: HTMLElement;
  private readonly elCompassDeg: HTMLElement;
  private readonly elCompassBeacon: HTMLElement;
  private readonly elReticle: HTMLElement;
  private readonly elCasSplitLabels: HTMLElement;
  private readonly elBanner: HTMLElement;
  private readonly elLockHint: HTMLElement;

  private readonly elChassisTag: HTMLElement;
  private readonly elLightTag: HTMLElement;
  private readonly elTimer: HTMLElement;
  private readonly elScore: HTMLElement;
  private readonly elHpText: HTMLElement;
  private readonly elOvershieldFill: HTMLElement;
  private readonly elShieldSegs: HTMLElement[];
  private readonly elBeacons: HTMLElement;
  private readonly elSignalVal: HTMLElement;
  private readonly elExplored: HTMLElement;
  private readonly elExploredFill: HTMLElement;
  private readonly elPulseDiamond: HTMLElement;
  private readonly elPulseFill: HTMLElement;
  private readonly elPulseText: HTMLElement;
  private readonly elEventFeed: HTMLElement;
  private readonly elVisorArcL: HTMLElement;
  private readonly elVisorArcR: HTMLElement;
  private readonly elVisorBoot: HTMLElement;
  private readonly elBootCallsign: HTMLElement;
  private bootTimerId: number | null = null;
  private previewSectorTitle: string | null = null;

  private readonly osdKeyMap = new Map<string, HTMLElement>();
  private readonly elMouseDot: HTMLElement;

  private readonly elModeBtn: HTMLButtonElement;
  private readonly elCasBtn: HTMLButtonElement;
  private readonly elCockpitBtn: HTMLButtonElement;
  private readonly elChassisBtn: HTMLButtonElement;
  private readonly elLightBtn: HTMLButtonElement;
  private readonly elWsInput: HTMLInputElement;

  private readonly elMissionModal: HTMLElement;
  private readonly elLevelGrid: HTMLElement;
  private readonly elModalHealth: HTMLElement;
  private readonly elSettleModal: HTMLElement;
  private readonly elSettleTitle: HTMLElement;
  private readonly elSettleSub: HTMLElement;
  private readonly elSettleScore: HTMLElement;
  private readonly elSettleBeacons: HTMLElement;
  private readonly elSettleHp: HTMLElement;
  private readonly elSettleExplored: HTMLElement;
  private readonly elSettleFreeRoamBtn: HTMLButtonElement;

  private levels: LevelSummary[] = [];
  private selectedLevelIdx = 0;
  private selectedChassis: CockpitVariant = 'vanguard';
  private lastDomUpdateMs = 0;
  private hasErrorBanner = false;
  private latestExploredPct = 0;
  private latestScanCooldownMax = 3.0;
  private settlementShownForStatus: string | null = null;
  private beaconHasTarget = false;
  private beaconBearingAnchorRad = 0.0;
  private beaconYawAnchorRad = 0.0;
  private latestLocalYawRad = 0.0;

  constructor(initialWsUrl: string, actions: HudActions) {
    this.elStatus = document.getElementById('hud-status')!;
    this.elHealth = document.getElementById('hud-health')!;
    this.elLinkDot = document.getElementById('hud-link-dot')!;
    this.elPillFps = document.getElementById('pill-fps')!;
    this.elPillNfps = document.getElementById('pill-nfps')!;
    this.elPillChunk = document.getElementById('pill-chunk')!;
    this.elPillBuf = document.getElementById('pill-buf')!;
    this.elPillRisk = document.getElementById('pill-risk')!;
    this.elDrawer = document.getElementById('hud-drawer')!;

    this.elRenderFps = document.getElementById('hud-render-fps')!;
    this.elNeuralFps = document.getElementById('hud-neural-fps')!;
    this.elChunkMs = document.getElementById('hud-chunk-ms')!;
    this.elBuffer = document.getElementById('hud-buffer')!;
    this.elLinkRtt = document.getElementById('hud-link-rtt')!;
    this.elAck = document.getElementById('hud-ack')!;
    this.elFrameGap = document.getElementById('hud-frame-gap')!;
    this.elStreamBw = document.getElementById('hud-stream-bw')!;
    this.elKeys = document.getElementById('hud-keys')!;
    this.elReconPts = document.getElementById('hud-recon-pts')!;
    this.elReconDist = document.getElementById('hud-recon-dist')!;
    this.elRiskFill = document.getElementById('hud-risk-fill')!;
    this.elRiskVal = document.getElementById('hud-risk-val')!;
    this.elModelName = document.getElementById('hud-model-name')!;

    this.elCompassTrack = document.getElementById('compass-track')!;
    this.elCompassDeg = document.getElementById('compass-deg')!;
    this.elCompassBeacon = document.getElementById('compass-beacon')!;
    this.elReticle = document.getElementById('reticle')!;
    this.elCasSplitLabels = document.getElementById('cas-split-labels')!;
    this.elBanner = document.getElementById('hud-banner')!;
    this.elLockHint = document.getElementById('hud-lock-hint')!;

    this.elChassisTag = document.getElementById('hud-chassis-tag')!;
    this.elLightTag = document.getElementById('hud-light-tag')!;
    this.elTimer = document.getElementById('hud-timer')!;
    this.elScore = document.getElementById('hud-score')!;
    this.elHpText = document.getElementById('hud-hp-text')!;
    this.elOvershieldFill = document.getElementById('hud-overshield-fill')!;
    this.elBeacons = document.getElementById('hud-beacons')!;
    this.elSignalVal = document.getElementById('hud-signal')!;
    this.elExplored = document.getElementById('hud-explored')!;
    this.elExploredFill = document.getElementById('hud-explored-fill')!;
    this.elPulseDiamond = document.getElementById('hud-pulse-diamond')!;
    this.elPulseFill = document.getElementById('hud-pulse-fill')!;
    this.elPulseText = document.getElementById('hud-pulse-text')!;
    this.elEventFeed = document.getElementById('hud-event-feed')!;
    this.elVisorArcL = document.getElementById('visor-arc-l')!;
    this.elVisorArcR = document.getElementById('visor-arc-r')!;
    this.elVisorBoot = document.getElementById('visor-boot')!;
    this.elBootCallsign = document.getElementById('boot-callsign')!;

    // Populate 10 Titan shield segments
    const segContainer = document.getElementById('hud-shield-segs')!;
    this.elShieldSegs = [];
    for (let i = 0; i < 10; i++) {
      const seg = document.createElement('span');
      seg.className = 'shield-seg filled';
      segContainer.appendChild(seg);
      this.elShieldSegs.push(seg);
    }

    // Populate 3 default beacon pips
    this.renderBeacons(0, 3);

    // Populate repeating 3-cycle compass tape (-360..+720 in 15 deg steps)
    for (let deg = -360; deg <= 720; deg += 15) {
      const norm = ((deg % 360) + 360) % 360;
      const tick = document.createElement('span');
      const card = COMPASS_LABELS[norm];
      tick.className = card ? 'c-tick cardinal' : 'c-tick';
      tick.textContent = card || String(norm).padStart(3, '0');
      this.elCompassTrack.appendChild(tick);
    }

    // Bind live keyboard OSD caps
    document.querySelectorAll<HTMLElement>('#input-osd kbd[data-key]').forEach((el) => {
      const k = el.dataset.key;
      if (k) this.osdKeyMap.set(k.toUpperCase(), el);
    });
    this.elMouseDot = document.getElementById('osd-mouse-dot')!;

    this.elModeBtn = document.getElementById('btn-mode') as HTMLButtonElement;
    this.elCasBtn = document.getElementById('btn-cas') as HTMLButtonElement;
    this.elCockpitBtn = document.getElementById('btn-cockpit') as HTMLButtonElement;
    this.elChassisBtn = document.getElementById('btn-chassis') as HTMLButtonElement;
    this.elLightBtn = document.getElementById('btn-light') as HTMLButtonElement;
    this.elWsInput = document.getElementById('ws-url-input') as HTMLInputElement;

    this.elMissionModal = document.getElementById('mission-modal')!;
    this.elLevelGrid = document.getElementById('modal-level-grid')!;
    this.elModalHealth = document.getElementById('modal-health-chip')!;
    this.elSettleModal = document.getElementById('settlement-modal')!;
    this.elSettleTitle = document.getElementById('settle-title')!;
    this.elSettleSub = document.getElementById('settle-sub')!;
    this.elSettleScore = document.getElementById('settle-score')!;
    this.elSettleBeacons = document.getElementById('settle-beacons')!;
    this.elSettleHp = document.getElementById('settle-hp')!;
    this.elSettleExplored = document.getElementById('settle-explored')!;
    this.elSettleFreeRoamBtn = document.getElementById('btn-settle-freeroam') as HTMLButtonElement;

    this.elWsInput.value = initialWsUrl;
    document.getElementById('btn-drawer')?.addEventListener('click', () => this.toggleDrawer());
    document.getElementById('btn-connect')?.addEventListener('click', () => actions.onConnectUrl(this.elWsInput.value));
    document.getElementById('btn-reset')?.addEventListener('click', () => actions.onReset());
    document.getElementById('btn-scan')?.addEventListener('click', () => actions.onTriggerScan());
    document.getElementById('btn-levels')?.addEventListener('click', () => this.setMissionModalOpen(true));
    this.elModeBtn.addEventListener('click', () => actions.onToggleMode());
    this.elCasBtn.addEventListener('click', () => actions.onToggleCas());
    this.elCockpitBtn.addEventListener('click', () => actions.onToggleCockpit());
    this.elChassisBtn.addEventListener('click', () => actions.onCycleChassis());
    this.elLightBtn.addEventListener('click', () => actions.onCycleLighting());

    // Mission select modal chassis buttons
    document.querySelectorAll<HTMLButtonElement>('#modal-chassis-grid .chassis-opt').forEach((btn) => {
      btn.addEventListener('click', () => {
        const ch = (btn.dataset.chassis as CockpitVariant) || 'vanguard';
        this.selectedChassis = ch;
        document.querySelectorAll('#modal-chassis-grid .chassis-opt').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
      });
    });

    document.getElementById('btn-modal-close')?.addEventListener('click', () => this.setMissionModalOpen(false));
    document.getElementById('btn-modal-deploy')?.addEventListener('click', () => {
      const lvl = this.levels[this.selectedLevelIdx];
      this.setMissionModalOpen(false);
      if (lvl) {
        actions.onDeployLevel(lvl, this.selectedChassis);
      }
    });

    document.getElementById('btn-settle-redeploy')?.addEventListener('click', () => {
      this.hideSettlement();
      actions.onReset();
    });
    this.elSettleFreeRoamBtn.addEventListener('click', () => {
      this.hideSettlement();
      actions.onFreeRoam();
    });
  }

  public setLevels(levels: LevelSummary[]): void {
    this.levels = levels;
    this.elLevelGrid.innerHTML = '';
    levels.forEach((lvl, idx) => {
      const card = document.createElement('button');
      card.type = 'button';
      card.className = idx === this.selectedLevelIdx ? 'level-card active' : 'level-card';
      card.innerHTML = `
        <img src="${lvl.preview}" alt="${lvl.title}" loading="eager" decoding="sync" />
        <div class="lc-body">
          <div class="lc-title">${lvl.title}</div>
          <div class="lc-sub">${lvl.subtitle}</div>
        </div>
      `;
      card.addEventListener('click', () => {
        this.selectedLevelIdx = idx;
        this.elLevelGrid.querySelectorAll('.level-card').forEach((c) => c.classList.remove('active'));
        card.classList.add('active');
      });
      this.elLevelGrid.appendChild(card);
    });
  }

  public isModalOpen(): boolean {
    return (
      !this.elMissionModal.classList.contains('hidden') ||
      !this.elSettleModal.classList.contains('hidden')
    );
  }

  public setMissionModalOpen(open: boolean): void {
    this.elMissionModal.classList.toggle('hidden', !open);
    if (open && document.pointerLockElement) {
      document.exitPointerLock();
    }
  }

  public hideSettlement(): void {
    this.elSettleModal.classList.add('hidden');
    this.settlementShownForStatus = null;
  }

  public toggleDrawer(force?: boolean): void {
    const collapse = force !== undefined ? !force : !this.elDrawer.classList.contains('collapsed');
    this.elDrawer.classList.toggle('collapsed', collapse);
  }

  public setStatus(status: string, detail = ''): void {
    this.elStatus.textContent = detail ? `${status} — ${detail}` : status;
    this.elLinkDot.className =
      status === 'STREAMING' ? 'dot ok' : status.includes('ERROR') || status === 'CLOSED' ? 'dot err' : 'dot';
  }

  public setHealth(health: HealthPayload | null, error?: string): void {
    if (!health) {
      this.elHealth.textContent = `OFFLINE (${error || 'unreachable'})`;
      this.elHealth.style.color = '#f87171';
      this.elModalHealth.textContent = `Server: OFFLINE (${error || 'unreachable'})`;
      this.elModalHealth.style.color = '#f87171';
      return;
    }
    const vram = health.vram_used_gb !== undefined ? ` | VRAM ${health.vram_used_gb.toFixed(1)}G` : '';
    const text = `${health.engine} | recon=${health.recon_backend} | warm=${String(health.warm)}${vram}`;
    this.elHealth.textContent = text;
    this.elHealth.style.color = health.warm ? '#4ade80' : '#fbbf24';
    this.elModalHealth.textContent = `Server: ONLINE · ${text}`;
    this.elModalHealth.style.color = health.warm ? '#4ade80' : '#fbbf24';
  }

  public showError(code: string, message: string): void {
    this.hasErrorBanner = true;
    this.elBanner.textContent = `SERVER ERROR [${code}]: ${message}`;
    this.elBanner.className = 'banner error';
    this.elBanner.style.display = 'block';
  }

  public clearError(): void {
    this.hasErrorBanner = false;
    this.elBanner.style.display = 'none';
  }

  public setPointerLocked(locked: boolean): void {
    this.elLockHint.style.opacity = locked ? '0.0' : '1.0';
  }

  public setPreviewSectorTitle(title: string | null): void {
    this.previewSectorTitle = title;
    if (title) {
      this.elEventFeed.textContent = title.toUpperCase();
    }
  }

  public triggerNeuralBoot(chassis: CockpitVariant): void {
    if (this.bootTimerId !== null) {
      window.clearTimeout(this.bootTimerId);
      this.bootTimerId = null;
    }
    this.elBootCallsign.textContent =
      chassis === 'imc_heavy'
        ? 'IMC-07 // COLD-STEEL TACTICAL TITAN'
        : 'BT-7274 // VANGUARD-CLASS TITAN';
    this.elVisorBoot.classList.remove('hidden');
    // Restart CSS keyframe animation cleanly
    void this.elVisorBoot.offsetWidth;
    this.bootTimerId = window.setTimeout(() => {
      this.elVisorBoot.classList.add('hidden');
      this.bootTimerId = null;
    }, 780);
  }

  public syncToggles(params: {
    mode: ControlMode;
    casMode: CasMode;
    cockpitOn: boolean;
    chassis: CockpitVariant;
    lightingMode: LightingMode;
    modelLabel: string;
  }): void {
    this.selectedChassis = params.chassis;
    document.body.classList.toggle('faction-imc', params.chassis === 'imc_heavy');
    document.body.classList.toggle('faction-vanguard', params.chassis !== 'imc_heavy');
    this.elModeBtn.textContent = `Ctrl [M]: ${params.mode === 'se3_pose' ? 'SE(3)' : 'KEYS'}`;
    this.elCasBtn.textContent = `CAS [C/V]: ${params.casMode.toUpperCase()}`;
    this.elCockpitBtn.textContent = `Cockpit [F]: ${params.cockpitOn ? 'ON' : 'OFF'}`;
    this.elChassisBtn.textContent = `Titan [T]: ${params.chassis === 'imc_heavy' ? 'IMC TITAN' : params.chassis.toUpperCase()}`;
    this.elLightBtn.textContent = `Light [L]: ${params.lightingMode.toUpperCase()}`;
    this.elChassisTag.textContent =
      params.chassis === 'imc_heavy'
        ? 'IMC · COLD-STEEL'
        : params.chassis === 'vanguard'
          ? 'BT-7274 · VANGUARD'
          : 'FALLBACK';
    this.elLightTag.textContent =
      params.lightingMode === 'hybrid' ? 'HYB' : params.lightingMode === 'coupled' ? 'CPL' : 'INT';
    this.elModelName.textContent = params.modelLabel;
    this.elCasSplitLabels.classList.toggle('hidden', params.casMode !== 'split');
  }

  public updateMapTelemetry(msg: MapUpdateMsg): void {
    const risk = Math.max(0, Math.min(1, Number(msg.collision_risk ?? 0)));
    const pct = Math.round(risk * 100);
    this.elReconPts.textContent = String(msg.consensus_points);
    this.elReconDist.textContent = `${Number(msg.nearest_obstacle_dist ?? 8).toFixed(2)}`;
    this.elRiskFill.style.width = `${pct}%`;
    this.elRiskFill.style.backgroundColor = risk > 0.6 ? '#ef4444' : risk > 0.3 ? '#f59e0b' : '#22d3ee';
    this.elRiskVal.textContent = risk.toFixed(2);
    this.elPillRisk.textContent = risk.toFixed(2);
    this.elPillRisk.style.color = risk > 0.55 ? '#f87171' : risk > 0.3 ? '#fbbf24' : '#67e8f9';
    this.elReticle.classList.toggle('danger', risk > 0.55);

    const expPct = Number(msg.explored_ratio ?? 0) * 100;
    if (expPct >= this.latestExploredPct) {
      this.latestExploredPct = expPct;
      this.elExplored.textContent = `${expPct.toFixed(1)}%`;
      this.elExploredFill.style.width = `${Math.min(100, expPct).toFixed(1)}%`;
    }
  }

  private renderBeacons(found: number, total: number): void {
    const count = Math.max(1, total);
    if (this.elBeacons.children.length !== count) {
      this.elBeacons.innerHTML = '';
      for (let i = 0; i < count; i++) {
        const pip = document.createElement('span');
        pip.className = 'beacon-pip';
        this.elBeacons.appendChild(pip);
      }
    }
    for (let i = 0; i < count; i++) {
      this.elBeacons.children[i].classList.toggle('found', i < found);
    }
  }

  public updateGameState(msg: GameStateMsg): void {
    const hpMax = Math.max(1, Number(msg.hp_max ?? 100));
    const hp = Math.max(0, Math.min(hpMax, Number(msg.hp ?? hpMax)));
    const frac = hp / hpMax;
    const filledSegs = Math.ceil(frac * this.elShieldSegs.length);
    const tier = frac <= 0.3 ? 'crit' : frac <= 0.6 ? 'warn' : 'filled';
    this.elShieldSegs.forEach((seg, idx) => {
      seg.className = idx < filledSegs ? `shield-seg ${tier}` : 'shield-seg';
    });
    this.elHpText.textContent = `${Math.round(frac * 100)}%`;
    // Overshield reflects healthy top-tier shield energy (drains smoothly as hull drops below 100%)
    const overshieldPct = Math.max(0, Math.min(100, (frac - 0.5) * 200));
    this.elOvershieldFill.style.width = `${overshieldPct.toFixed(0)}%`;

    this.elScore.textContent = String(Math.round(msg.score ?? 0)).padStart(4, '0');
    this.renderBeacons(msg.artifacts_found ?? 0, msg.artifacts_total ?? 3);

    if (typeof msg.explored_ratio === 'number') {
      this.latestExploredPct = msg.explored_ratio * 100;
      this.elExplored.textContent = `${this.latestExploredPct.toFixed(1)}%`;
      this.elExploredFill.style.width = `${Math.min(100, this.latestExploredPct).toFixed(1)}%`;
    }

    const remSec = Math.max(0, Number(msg.time_remaining_s ?? 0));
    const mins = Math.floor(remSec / 60);
    const secs = Math.floor(remSec % 60);
    this.elTimer.textContent = msg.free_roam
      ? 'FREE'
      : `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
    this.elTimer.classList.toggle('urgent', !msg.free_roam && remSec <= 25);

    const cd = Math.max(0, Number(msg.scan_cooldown_s ?? 0));
    if (cd > this.latestScanCooldownMax) this.latestScanCooldownMax = cd;
    const readyRatio = cd <= 0.01 ? 1.0 : Math.max(0, 1 - cd / Math.max(this.latestScanCooldownMax, 1));
    this.elPulseFill.style.height = `${Math.round(readyRatio * 100)}%`;
    const isCooling = cd > 0.05;

    // Spatial beacon tracking state (60 Hz compass diamond + reticle lock + wing readout)
    const activeTarget =
      msg.status === 'playing' &&
      !msg.free_roam &&
      Array.isArray(msg.active_beacon_xyz) &&
      msg.active_beacon_xyz.length >= 3;
    const prox = activeTarget ? Math.max(0, Math.min(1, Number(msg.beacon_proximity ?? 0))) : 0;
    const inRange = activeTarget && Boolean(msg.beacon_in_range);
    this.beaconHasTarget = activeTarget;
    if (activeTarget && typeof msg.beacon_bearing_rad === 'number' && Number.isFinite(msg.beacon_bearing_rad)) {
      this.beaconBearingAnchorRad = msg.beacon_bearing_rad;
      this.beaconYawAnchorRad = this.latestLocalYawRad;
    }
    this.elCompassBeacon.classList.toggle('hidden', !activeTarget);
    this.elCompassBeacon.classList.toggle('in-range', inRange);
    this.elReticle.classList.toggle('lock-ready', inRange);

    if (!activeTarget) {
      this.elSignalVal.textContent = msg.status === 'won' || msg.free_roam ? 'CLEAR' : 'SCAN';
      this.elSignalVal.classList.remove('lock');
    } else if (inRange) {
      this.elSignalVal.textContent = 'LOCK';
      this.elSignalVal.classList.add('lock');
    } else {
      this.elSignalVal.textContent = `SIG ${Math.round(prox * 100)}%`;
      this.elSignalVal.classList.remove('lock');
    }

    const canLockNow = inRange && !isCooling;
    this.elPulseDiamond.classList.toggle('ready', !isCooling);
    this.elPulseDiamond.classList.toggle('cooling', isCooling);
    this.elPulseDiamond.classList.toggle('lock-ready', canLockNow);
    this.elPulseText.textContent = isCooling ? `${cd.toFixed(1)}s` : canLockNow ? 'LOCK BEACON' : 'SONAR READY';
    this.elPulseText.classList.toggle('cooling', isCooling);
    this.elPulseText.classList.toggle('lock-ready', canLockNow);

    let evText = msg.active_event || 'SECTOR MONITORING ACTIVE';
    if (this.previewSectorTitle && /MISSION ONLINE/i.test(evText)) {
      evText = this.previewSectorTitle.toUpperCase();
    }
    this.elEventFeed.textContent = evText;
    const isAlert = /IMPACT|CRITICAL|EXPIRED|FAILURE/i.test(evText);
    const isSuccess = /LOCKED|COMPLETE|FREE ROAM/i.test(evText);
    this.elEventFeed.className = isAlert ? 'event-feed alert' : isSuccess ? 'event-feed success' : 'event-feed';

    if ((msg.status === 'won' || msg.status === 'lost') && this.settlementShownForStatus !== msg.status) {
      this.settlementShownForStatus = msg.status;
      if (document.pointerLockElement) document.exitPointerLock();
      const won = msg.status === 'won';
      this.elSettleTitle.textContent = won ? 'MISSION COMPLETE' : 'MISSION FAILED';
      this.elSettleTitle.style.color = won ? '#4ade80' : '#f87171';
      this.elSettleSub.textContent = evText;
      this.elSettleScore.textContent = String(Math.round(msg.score ?? 0));
      this.elSettleBeacons.textContent = `${msg.artifacts_found ?? 0} / ${msg.artifacts_total ?? 3}`;
      this.elSettleHp.textContent = `${Math.round(frac * 100)}%`;
      this.elSettleExplored.textContent = `${this.latestExploredPct.toFixed(1)}%`;
      this.elSettleFreeRoamBtn.style.display = won ? 'inline-block' : 'none';
      this.elSettleModal.classList.remove('hidden');
    } else if (msg.status === 'playing' && this.settlementShownForStatus !== null) {
      this.hideSettlement();
    }
  }

  public updateTick(params: {
    nowMs: number;
    renderFps: number;
    neuralFps: number;
    chunkGenMs: number;
    bufferDepth: number;
    bufferCap: number;
    ackEventId: number;
    ackRttMs: number;
    wsLinkRttMs: number | null;
    wsPingStallMs: number;
    httpProbeRttMs: number | null;
    frameGapMs: number;
    maxFrameGapMs: number;
    streamMbps: number;
    avgFrameKb: number;
    serverDroppedFrames: number;
    calibratingRemainSec: number;
    activeKeys: Set<string>;
    yawRad: number;
    pitchRad: number;
    moveMag: number;
    lookRateX: number;
    lookRateY: number;
    pulseActive: boolean;
    modelLabel: string;
  }): void {
    // 60 Hz smooth compass scroll, live target diamond bearing, & curved visor pitch parallax
    this.latestLocalYawRad = params.yawRad;
    const yawDeg = (((params.yawRad * 180) / Math.PI) % 360 + 360) % 360;
    const zeroOffsetPx = 24 * COMPASS_PX_PER_15DEG + COMPASS_PX_PER_15DEG * 0.5;
    const shiftPx = zeroOffsetPx + (yawDeg / 15) * COMPASS_PX_PER_15DEG;
    this.elCompassTrack.style.transform = `translateX(${-shiftPx.toFixed(1)}px)`;

    if (this.beaconHasTarget) {
      // Combine LingBot-Map relative bearing with smooth 60 Hz local yaw delta since last map_update
      const dYaw = params.yawRad - this.beaconYawAnchorRad;
      let relRad = this.beaconBearingAnchorRad - dYaw;
      relRad = Math.atan2(Math.sin(relRad), Math.cos(relRad));
      const relDeg = (relRad * 180) / Math.PI;
      const maxSpanDeg = 55;
      const clampedDeg = Math.max(-maxSpanDeg, Math.min(maxSpanDeg, relDeg));
      const pxOffset = (clampedDeg / 15) * COMPASS_PX_PER_15DEG;
      this.elCompassBeacon.style.transform = `translate(calc(-50% + ${pxOffset.toFixed(1)}px), -50%)`;
      this.elCompassBeacon.classList.toggle('off-left', relDeg < -maxSpanDeg);
      this.elCompassBeacon.classList.toggle('off-right', relDeg > maxSpanDeg);
    }

    const pitchOffsetPx = Math.max(-28, Math.min(28, params.pitchRad * 46));
    const arcTx = `translateY(calc(-50% + ${pitchOffsetPx.toFixed(1)}px))`;
    this.elVisorArcL.style.transform = arcTx;
    this.elVisorArcR.style.transform = arcTx;
    this.elReticle.classList.toggle('moving', params.moveMag > 0.12);

    // 60 Hz mouse velocity dot in Input OSD
    const mx = Math.max(-13, Math.min(13, params.lookRateX * 13));
    const my = Math.max(-13, Math.min(13, -params.lookRateY * 13));
    this.elMouseDot.style.transform = `translate(calc(-50% + ${mx.toFixed(1)}px), calc(-50% + ${my.toFixed(1)}px))`;

    if (!this.hasErrorBanner) {
      if (params.calibratingRemainSec > 0) {
        this.elBanner.textContent = `CALIBRATING 3D RADAR (${params.calibratingRemainSec.toFixed(1)}s) — HOLD`;
        this.elBanner.className = 'banner calib';
        this.elBanner.style.display = 'block';
      } else if (this.elBanner.classList.contains('calib')) {
        this.elBanner.style.display = 'none';
      }
    }

    if (params.nowMs - this.lastDomUpdateMs < 55) return;
    this.lastDomUpdateMs = params.nowMs;

    this.elCompassDeg.textContent = `${String(Math.round(yawDeg) % 360).padStart(3, '0')}°`;
    this.elPillFps.textContent = String(params.renderFps);
    this.elPillNfps.textContent = String(params.neuralFps);
    this.elPillChunk.textContent = params.chunkGenMs.toFixed(0);
    this.elPillBuf.textContent = `${params.bufferDepth}/${params.bufferCap}`;

    this.elRenderFps.textContent = String(params.renderFps);
    this.elNeuralFps.textContent = String(params.neuralFps);
    this.elChunkMs.textContent = `${params.chunkGenMs.toFixed(0)} ms`;
    this.elBuffer.textContent = `${params.bufferDepth} / ${params.bufferCap}`;

    // 1. Pure Link RTT (WS ping/pong + HTTP probe) — zero GPU involvement
    const httpTxt =
      params.httpProbeRttMs !== null ? ` (HTTP ${params.httpProbeRttMs.toFixed(0)}ms)` : '';
    if (params.wsPingStallMs >= 1200) {
      this.elLinkRtt.textContent = `STALL ${(params.wsPingStallMs / 1000).toFixed(1)}s!${httpTxt}`;
      this.elLinkRtt.style.color = '#f87171';
    } else if (params.wsLinkRttMs !== null) {
      this.elLinkRtt.textContent = `${params.wsLinkRttMs.toFixed(0)} ms${httpTxt}`;
      this.elLinkRtt.style.color =
        params.wsLinkRttMs > 420 ? '#f87171' : params.wsLinkRttMs > 280 ? '#fbbf24' : '#4ade80';
    } else {
      this.elLinkRtt.textContent = params.httpProbeRttMs !== null ? `probing${httpTxt}` : '--';
      this.elLinkRtt.style.color = '';
    }

    // 2. True Streaming E2E Input-to-Frame Latency (control -> GPU chunk -> encode -> browser)
    this.elAck.textContent = `#${params.ackEventId} (${params.ackRttMs.toFixed(0)} ms)`;

    // 3. Live Inter-Frame Arrival Gap & Peak Stall (pinpoints freezes immediately!)
    if (params.frameGapMs > 0 || params.maxFrameGapMs > 0) {
      const gapStr =
        params.frameGapMs >= 1000
          ? `${(params.frameGapMs / 1000).toFixed(1)}s`
          : `${params.frameGapMs.toFixed(0)} ms`;
      const maxStr =
        params.maxFrameGapMs >= 1000
          ? `${(params.maxFrameGapMs / 1000).toFixed(1)}s`
          : `${params.maxFrameGapMs.toFixed(0)} ms`;
      this.elFrameGap.textContent = `${gapStr} · max ${maxStr}`;
      this.elFrameGap.style.color =
        params.frameGapMs >= 2200 ? '#f87171' : params.frameGapMs >= 1200 ? '#fbbf24' : '';
    } else {
      this.elFrameGap.textContent = '--';
      this.elFrameGap.style.color = '';
    }

    // 4. Live Stream Bandwidth, Average Frame Size & Server Dropped Frames
    this.elStreamBw.textContent = `${params.streamMbps.toFixed(2)} Mbps · ${params.avgFrameKb.toFixed(0)} KB · drop ${params.serverDroppedFrames}`;
    this.elStreamBw.style.color = params.serverDroppedFrames > 0 ? '#fbbf24' : '';

    this.elModelName.textContent = params.modelLabel;

    // Highlight live keys in bottom-left Demo Input OSD
    this.osdKeyMap.forEach((el, key) => {
      let on = params.activeKeys.has(key);
      if (key === 'SPACE') on = on || params.pulseActive;
      el.classList.toggle('active', on);
    });
    this.elKeys.textContent =
      Math.hypot(params.lookRateX, params.lookRateY) > 0.08 ? 'TURNING' : 'LOOK';
  }
}
