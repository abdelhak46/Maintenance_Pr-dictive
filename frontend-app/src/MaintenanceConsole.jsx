import React, { useState, useCallback } from "react";

const API_URL = "http://localhost:8000/predict";

// ---------------------------------------------------------------
// Définition des capteurs : bornes réalistes issues du dataset AI4I
// ---------------------------------------------------------------
const SENSORS = [
  {
    key: "air_temperature",
    label: "Température de l'air",
    unit: "K",
    min: 295, max: 305, step: 0.1, default: 298.5,
    icon: "M12 2a4 4 0 00-4 4v8.5a5.5 5.5 0 105.6 0V6a1.6 1.6 0 00-1.6-1.6z",
    hint: "Ambiante, mesurée près de la machine",
  },
  {
    key: "process_temperature",
    label: "Température du process",
    unit: "K",
    min: 305, max: 315, step: 0.1, default: 309.0,
    icon: "M12 2a4 4 0 00-4 4v8.5a5.5 5.5 0 105.6 0V6a1.6 1.6 0 00-1.6-1.6z",
    hint: "Interne, générée par l'usinage",
  },
  {
    key: "rotational_speed",
    label: "Vitesse de rotation",
    unit: "rpm",
    min: 1150, max: 2900, step: 1, default: 1500,
    icon: "M12 4V2M12 22v-2M4 12H2M22 12h-2M5.6 5.6L4.2 4.2M19.8 19.8l-1.4-1.4M5.6 18.4l-1.4 1.4M19.8 4.2l-1.4 1.4",
    hint: "Broche / axe principal",
  },
  {
    key: "torque",
    label: "Couple",
    unit: "Nm",
    min: 3, max: 77, step: 0.1, default: 40,
    icon: "M12 8a4 4 0 100 8 4 4 0 000-8zM12 2v2M12 20v2M2 12h2M20 12h2",
    hint: "Résistance mécanique mesurée",
  },
  {
    key: "tool_wear",
    label: "Usure de l'outil",
    unit: "min",
    min: 0, max: 253, step: 1, default: 20,
    icon: "M14.7 3.3a1 1 0 00-1.4 0L4.6 12l3 3L4 18.6 5.4 20 8 17.4l3 3 8.7-8.7a1 1 0 000-1.4l-5-5z",
    hint: "Temps cumulé d'utilisation",
  },
];

const TYPE_OPTIONS = [
  { value: "L", label: "L — Faible qualité" },
  { value: "M", label: "M — Qualité moyenne" },
  { value: "H", label: "H — Haute qualité" },
];

const FAILURE_LABELS = {
  TWF: "Usure de l'outil",
  HDF: "Dissipation thermique",
  PWF: "Puissance anormale",
  OSF: "Surcharge mécanique",
  RNF: "Panne aléatoire",
};

function clamp(v, min, max) {
  return Math.min(max, Math.max(min, v));
}

// ---------------------------------------------------------------
// Icône générique (trait, cohérente avec le thème capteur)
// ---------------------------------------------------------------
function Icon({ path, className = "w-4 h-4" }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"
      strokeLinecap="round" strokeLinejoin="round" className={className}>
      <path d={path} />
    </svg>
  );
}

// ---------------------------------------------------------------
// Un "capteur" = label + slider + input numérique synchronisés
// ---------------------------------------------------------------
function SensorField({ sensor, value, onChange }) {
  const pct = ((value - sensor.min) / (sensor.max - sensor.min)) * 100;

  const handleSlider = (e) => onChange(parseFloat(e.target.value));
  const handleNumber = (e) => {
    const raw = e.target.value;
    if (raw === "") { onChange(""); return; }
    const num = parseFloat(raw);
    if (!isNaN(num)) onChange(num);
  };
  const handleBlur = () => {
    if (value === "" || isNaN(value)) { onChange(sensor.default); return; }
    onChange(clamp(value, sensor.min, sensor.max));
  };

  return (
    <div className="group">
      <div className="flex items-center justify-between mb-1.5">
        <div className="flex items-center gap-2">
          <span className="flex items-center justify-center w-6 h-6 rounded-md bg-sky-50 text-sky-600 shrink-0"
                style={{ background: "var(--sensor-soft)", color: "var(--sensor)" }}>
            <Icon path={sensor.icon} className="w-3.5 h-3.5" />
          </span>
          <label className="text-sm font-medium text-slate-700">{sensor.label}</label>
        </div>
        <div className="flex items-center gap-1">
          <input
            type="number"
            value={value}
            step={sensor.step}
            onChange={handleNumber}
            onBlur={handleBlur}
            aria-label={`${sensor.label} en ${sensor.unit}`}
            className="w-20 text-right tabular text-sm font-semibold rounded-md border px-2 py-1 bg-white"
            style={{ borderColor: "var(--line)", color: "var(--ink)" }}
          />
          <span className="text-xs font-medium w-8" style={{ color: "var(--ink-soft)" }}>{sensor.unit}</span>
        </div>
      </div>
      <input
        type="range"
        min={sensor.min}
        max={sensor.max}
        step={sensor.step}
        value={typeof value === "number" ? value : sensor.default}
        onChange={handleSlider}
        aria-label={`Curseur ${sensor.label}`}
        className="w-full"
        style={{
          background: `linear-gradient(to right, var(--sensor) ${pct}%, var(--line) ${pct}%)`
        }}
      />
      <div className="flex justify-between mt-1">
        <span className="text-[11px]" style={{ color: "var(--ink-soft)" }}>{sensor.hint}</span>
        <span className="text-[11px] tabular" style={{ color: "var(--ink-soft)" }}>
          {sensor.min}–{sensor.max}
        </span>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------
// Voyant de statut principal (le "signature element" du dashboard)
// ---------------------------------------------------------------
function StatusBeacon({ state, result }) {
  if (state === "idle") {
    return (
      <div className="flex flex-col items-center justify-center py-10 text-center">
        <div className="w-20 h-20 rounded-full flex items-center justify-center mb-4"
             style={{ background: "var(--line)" }}>
          <Icon path="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" className="w-8 h-8" style={{color: "var(--ink-soft)"}} />
        </div>
        <p className="font-display font-semibold text-slate-500">En attente de mesures</p>
        <p className="text-sm mt-1 max-w-xs" style={{ color: "var(--ink-soft)" }}>
          Ajustez les capteurs à gauche puis lancez le diagnostic.
        </p>
      </div>
    );
  }

  if (state === "loading") {
    return (
      <div className="flex flex-col items-center justify-center py-10">
        <div className="w-16 h-16 rounded-full border-4 mb-4 spin-slow"
             style={{ borderColor: "var(--line)", borderTopColor: "var(--sensor)" }} />
        <p className="font-display font-medium" style={{ color: "var(--ink-soft)" }}>Analyse en cours…</p>
      </div>
    );
  }

  if (state === "error") {
    return (
      <div className="flex flex-col items-center justify-center py-10 text-center card-enter">
        <div className="w-20 h-20 rounded-full flex items-center justify-center mb-4"
             style={{ background: "var(--danger-soft)" }}>
          <Icon path="M12 9v4m0 4h.01M10.29 3.86l-8.18 14.18A2 2 0 004.02 21h15.96a2 2 0 001.91-2.96L13.71 3.86a2 2 0 00-3.42 0z"
                className="w-8 h-8" style={{color: "var(--danger)"}} />
        </div>
        <p className="font-display font-semibold" style={{ color: "var(--danger)" }}>Connexion à l'API impossible</p>
        <p className="text-sm mt-1 max-w-xs" style={{ color: "var(--ink-soft)" }}>
          Vérifiez que le serveur FastAPI tourne sur <code className="px-1 py-0.5 rounded bg-slate-100">localhost:8000</code>.
        </p>
      </div>
    );
  }

  const isFailure = result.prediction === 1;
  const ringClass = isFailure ? "ring-danger" : "ring-ok";
  const mainColor = isFailure ? "var(--danger)" : "var(--success)";
  const softColor = isFailure ? "var(--danger-soft)" : "var(--success-soft)";
  const proba = isFailure ? result.probabilite_panne : result.probabilite_pas_panne;

  return (
    <div className="flex flex-col items-center py-8 card-enter">
      <div className={`w-24 h-24 rounded-full flex items-center justify-center mb-4 ${ringClass}`}
           style={{ background: softColor }}>
        <Icon
          path={isFailure
            ? "M12 9v4m0 4h.01M10.29 3.86l-8.18 14.18A2 2 0 004.02 21h15.96a2 2 0 001.91-2.96L13.71 3.86a2 2 0 00-3.42 0z"
            : "M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"}
          className="w-10 h-10"
          style={{ color: mainColor }}
        />
      </div>
      <p className="font-display text-2xl font-bold" style={{ color: mainColor }}>{result.resultat}</p>
      <p className="text-sm mt-1 tabular" style={{ color: "var(--ink-soft)" }}>
        Confiance du modèle : <span className="font-semibold" style={{color: mainColor}}>{(proba * 100).toFixed(1)}%</span>
      </p>

      <div className="w-full max-w-xs mt-5 space-y-2.5">
        <ProbaBar label="Pas de panne" value={result.probabilite_pas_panne} color="var(--success)" />
        <ProbaBar label="Panne" value={result.probabilite_panne} color="var(--danger)" />
      </div>
    </div>
  );
}

function ProbaBar({ label, value, color }) {
  const pct = (value * 100).toFixed(1);
  return (
    <div>
      <div className="flex justify-between text-xs mb-1">
        <span style={{ color: "var(--ink-soft)" }}>{label}</span>
        <span className="tabular font-semibold" style={{ color: "var(--ink)" }}>{pct}%</span>
      </div>
      <div className="h-2 rounded-full overflow-hidden" style={{ background: "var(--line)" }}>
        <div className="h-full rounded-full bar-fill" style={{ width: `${pct}%`, background: color }} />
      </div>
    </div>
  );
}

// ---------------------------------------------------------------
// Détail du type de panne (étage 2) — affiché seulement si panne
// ---------------------------------------------------------------
function FailureTypeDetail({ result }) {
  if (result.prediction !== 1 || !result.type_panne_code) return null;

  const entries = Object.entries(result.probabilites_type_panne || {})
    .sort((a, b) => b[1] - a[1]);
  const maxVal = entries.length ? entries[0][1] : 1;

  return (
    <div className="mt-5 pt-5 border-t card-enter" style={{ borderColor: "var(--line)" }}>
      <div className="flex items-center gap-2 mb-3">
        <span className="flex items-center justify-center w-6 h-6 rounded-md"
              style={{ background: "var(--amber-soft)", color: "var(--amber)" }}>
          <Icon path="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" className="w-3.5 h-3.5" />
        </span>
        <h3 className="text-sm font-semibold" style={{ color: "var(--ink)" }}>Type de panne le plus probable</h3>
      </div>

      <div className="rounded-lg p-3 mb-3 flex items-center justify-between"
           style={{ background: "var(--amber-soft)" }}>
        <div>
          <p className="font-display font-bold" style={{ color: "var(--amber)" }}>
            {FAILURE_LABELS[result.type_panne_code] || result.type_panne_probable}
          </p>
          <p className="text-xs font-mono mt-0.5" style={{ color: "var(--ink-soft)" }}>{result.type_panne_code}</p>
        </div>
        <span className="text-lg font-display font-bold tabular" style={{ color: "var(--amber)" }}>
          {(entries[0][1] * 100).toFixed(0)}%
        </span>
      </div>

      <div className="space-y-2">
        {entries.map(([code, val]) => (
          <div key={code} className="flex items-center gap-2">
            <span className="text-xs w-32 shrink-0" style={{ color: "var(--ink-soft)" }}>
              {FAILURE_LABELS[code] || code}
            </span>
            <div className="flex-1 h-1.5 rounded-full overflow-hidden" style={{ background: "var(--line)" }}>
              <div
                className="h-full rounded-full bar-fill"
                style={{
                  width: `${(val / maxVal) * 100}%`,
                  background: code === entries[0][0] ? "var(--amber)" : "#CBD5E1",
                }}
              />
            </div>
            <span className="text-xs tabular w-10 text-right" style={{ color: "var(--ink)" }}>
              {(val * 100).toFixed(1)}%
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------
// Historique de session (dernières prédictions testées)
// ---------------------------------------------------------------
function HistoryPanel({ history, onSelect }) {
  if (history.length === 0) return null;
  return (
    <div className="mt-6">
      <h3 className="text-xs font-semibold uppercase tracking-wide mb-2.5" style={{ color: "var(--ink-soft)" }}>
        Historique de session
      </h3>
      <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
        {history.map((h, i) => (
          <button
            key={i}
            onClick={() => onSelect(h)}
            className="w-full flex items-center justify-between text-left px-3 py-2 rounded-lg border bg-white hover:shadow-sm transition-shadow"
            style={{ borderColor: "var(--line)" }}
          >
            <div className="flex items-center gap-2 min-w-0">
              <span className="w-2 h-2 rounded-full shrink-0"
                    style={{ background: h.prediction === 1 ? "var(--danger)" : "var(--success)" }} />
              <span className="text-xs font-medium truncate" style={{ color: "var(--ink)" }}>
                {h.resultat}{h.type_panne_code ? ` · ${h.type_panne_code}` : ""}
              </span>
            </div>
            <span className="text-[11px] tabular shrink-0" style={{ color: "var(--ink-soft)" }}>{h.time}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------
// Composant principal : MaintenanceConsole
// ---------------------------------------------------------------
export default function MaintenanceConsole() {
  const [type, setType] = useState("M");
  const [values, setValues] = useState(() =>
    Object.fromEntries(SENSORS.map(s => [s.key, s.default]))
  );
  const [state, setState] = useState("idle"); // idle | loading | done | error
  const [result, setResult] = useState(null);
  const [errorDetail, setErrorDetail] = useState("");
  const [history, setHistory] = useState([]);

  const updateValue = useCallback((key, val) => {
    setValues(prev => ({ ...prev, [key]: val }));
  }, []);

  const runPrediction = useCallback(async () => {
    setState("loading");
    setErrorDetail("");

    const payload = {
      Type: type,
      air_temperature: values.air_temperature,
      process_temperature: values.process_temperature,
      rotational_speed: values.rotational_speed,
      torque: values.torque,
      tool_wear: values.tool_wear,
    };

    try {
      const res = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        let detail = `Erreur ${res.status}`;
        try {
          const errJson = await res.json();
          if (errJson.detail) detail = typeof errJson.detail === "string" ? errJson.detail : JSON.stringify(errJson.detail);
        } catch (_) {}
        setErrorDetail(detail);
        setState("error");
        return;
      }

      const data = await res.json();
      setResult(data);
      setState("done");
      setHistory(prev => [
        { ...data, time: new Date().toLocaleTimeString("fr-FR", { hour: "2-digit", minute: "2-digit" }) },
        ...prev,
      ].slice(0, 8));
    } catch (err) {
      setErrorDetail(err.message || "Le serveur n'a pas répondu.");
      setState("error");
    }
  }, [type, values]);

  const loadFromHistory = useCallback((h) => {
    setResult(h);
    setState("done");
  }, []);

  const allValid = SENSORS.every(s => {
    const v = values[s.key];
    return typeof v === "number" && !isNaN(v) && v >= s.min && v <= s.max;
  });

  return (
    <div className="min-h-screen" style={{
      background: "var(--bg)",
      backgroundImage: "radial-gradient(circle at 1px 1px, rgba(30,41,59,0.045) 1px, transparent 0)",
      backgroundSize: "22px 22px",
      color: "var(--ink)",
      fontFamily: "'Inter', sans-serif",
    }}>
      <style>{`
        :root {
          --ink: #1E293B;
          --ink-soft: #64748B;
          --bg: #F7F8FA;
          --card: #FFFFFF;
          --line: #E2E8F0;
          --amber: #EA580C;
          --amber-soft: #FFF1E8;
          --success: #16A34A;
          --success-soft: #ECFDF3;
          --danger: #DC2626;
          --danger-soft: #FEF2F2;
          --sensor: #0EA5E9;
          --sensor-soft: #F0F9FF;
        }
        .font-display { font-family: 'Space Grotesk', sans-serif; }
        .tabular { font-variant-numeric: tabular-nums; }

        input[type="range"] {
          -webkit-appearance: none;
          appearance: none;
          height: 4px;
          border-radius: 999px;
          background: var(--line);
          outline: none;
        }
        input[type="range"]::-webkit-slider-thumb {
          -webkit-appearance: none;
          width: 16px;
          height: 16px;
          border-radius: 50%;
          background: var(--sensor);
          border: 3px solid white;
          box-shadow: 0 1px 4px rgba(14,165,233,0.5);
          cursor: pointer;
          margin-top: -6px;
        }
        input[type="range"]::-moz-range-thumb {
          width: 16px;
          height: 16px;
          border-radius: 50%;
          background: var(--sensor);
          border: 3px solid white;
          box-shadow: 0 1px 4px rgba(14,165,233,0.5);
          cursor: pointer;
          border: none;
        }
        input[type="range"]:focus-visible {
          box-shadow: 0 0 0 3px rgba(14,165,233,0.3);
        }
        input[type="number"]:focus-visible, select:focus-visible {
          outline: 2px solid var(--sensor);
          outline-offset: 1px;
        }

        @keyframes pulse-ring {
          0% { box-shadow: 0 0 0 0 rgba(220,38,38,0.35); }
          70% { box-shadow: 0 0 0 14px rgba(220,38,38,0); }
          100% { box-shadow: 0 0 0 0 rgba(220,38,38,0); }
        }
        @keyframes pulse-ring-ok {
          0% { box-shadow: 0 0 0 0 rgba(22,163,74,0.35); }
          70% { box-shadow: 0 0 0 14px rgba(22,163,74,0); }
          100% { box-shadow: 0 0 0 0 rgba(22,163,74,0); }
        }
        .ring-danger { animation: pulse-ring 2.2s infinite; }
        .ring-ok { animation: pulse-ring-ok 2.2s infinite; }

        @keyframes spin { to { transform: rotate(360deg); } }
        .spin-slow { animation: spin 0.9s linear infinite; }

        @media (prefers-reduced-motion: reduce) {
          .ring-danger, .ring-ok, .spin-slow { animation: none; }
          * { transition: none !important; }
        }

        ::-webkit-scrollbar { width: 8px; height: 8px; }
        ::-webkit-scrollbar-thumb { background: #CBD5E1; border-radius: 4px; }

        .bar-fill { transition: width 0.6s cubic-bezier(0.16, 1, 0.3, 1); }
        .card-enter { animation: card-in 0.35s cubic-bezier(0.16, 1, 0.3, 1); }
        @keyframes card-in {
          from { opacity: 0; transform: translateY(6px); }
          to { opacity: 1; transform: translateY(0); }
        }
      `}</style>

      {/* Header */}
      <header className="border-b" style={{ borderColor: "var(--line)", background: "rgba(255,255,255,0.85)", backdropFilter: "blur(8px)" }}>
        <div className="max-w-6xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg flex items-center justify-center"
                 style={{ background: "var(--amber)" }}>
              <Icon path="M13 2L3 14h7l-1 8 10-12h-7l1-8z" className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="font-display font-bold text-lg leading-tight"> Maintenance Prédictive</h1>
              <p className="text-xs" style={{ color: "var(--ink-soft)" }}>Diagnostic machine  · modèle Random Forest</p>
            </div>
          </div>
          
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-6 py-8 grid grid-cols-1 lg:grid-cols-5 gap-6">
        {/* Colonne capteurs */}
        <section className="lg:col-span-3 rounded-2xl border bg-white p-6"
                  style={{ borderColor: "var(--line)" }}>
          <div className="flex items-center justify-between mb-5">
            <h2 className="font-display font-semibold text-base">Mesures capteurs</h2>
            <span className="text-xs" style={{ color: "var(--ink-soft)" }}>6 paramètres</span>
          </div>

          {/* Type de produit */}
          <div className="mb-6">
            <label className="text-sm font-medium text-slate-700 mb-1.5 block">Qualité du produit</label>
            <div className="grid grid-cols-3 gap-2">
              {TYPE_OPTIONS.map(opt => (
                <button
                  key={opt.value}
                  onClick={() => setType(opt.value)}
                  className="text-sm font-medium py-2.5 rounded-lg border transition-colors"
                  style={{
                    borderColor: type === opt.value ? "var(--sensor)" : "var(--line)",
                    background: type === opt.value ? "var(--sensor-soft)" : "white",
                    color: type === opt.value ? "var(--sensor)" : "var(--ink-soft)",
                  }}
                >
                  {opt.value}
                </button>
              ))}
            </div>
            <p className="text-[11px] mt-1" style={{ color: "var(--ink-soft)" }}>
              {TYPE_OPTIONS.find(o => o.value === type)?.label}
            </p>
          </div>

          <div className="space-y-5">
            {SENSORS.map(sensor => (
              <SensorField
                key={sensor.key}
                sensor={sensor}
                value={values[sensor.key]}
                onChange={(v) => updateValue(sensor.key, v)}
              />
            ))}
          </div>

          <button
            onClick={runPrediction}
            disabled={!allValid || state === "loading"}
            className="w-full mt-7 py-3 rounded-xl font-display font-semibold text-white flex items-center justify-center gap-2 transition-transform active:scale-[0.98] disabled:opacity-50 disabled:cursor-not-allowed"
            style={{ background: "var(--amber)" }}
          >
            {state === "loading" ? (
              <>
                <span className="w-4 h-4 rounded-full border-2 border-white/40 border-t-white spin-slow" />
                Diagnostic en cours…
              </>
            ) : (
              <>
                <Icon path="M13 2L3 14h7l-1 8 10-12h-7l1-8z" className="w-4 h-4" />
                Lancer le diagnostic
              </>
            )}
          </button>
          {!allValid && (
            <p className="text-xs text-center mt-2" style={{ color: "var(--danger)" }}>
              Une ou plusieurs valeurs sont hors des bornes autorisées.
            </p>
          )}
        </section>

        {/* Colonne résultat */}
        <section className="lg:col-span-2 rounded-2xl border bg-white p-6 flex flex-col"
                  style={{ borderColor: "var(--line)" }}>
          <div className="flex items-center justify-between mb-1">
            <h2 className="font-display font-semibold text-base">Diagnostic</h2>
            {state === "done" && (
              <span className="text-[11px] px-2 py-0.5 rounded-full font-medium"
                    style={{ background: "var(--line)", color: "var(--ink-soft)" }}>
                Seuil {result.seuil_utilise}
              </span>
            )}
          </div>

          {state === "error" ? (
            <div>
              <StatusBeacon state="error" />
              {errorDetail && (
                <p className="text-xs text-center px-4 py-2 rounded-lg" style={{ background: "var(--danger-soft)", color: "var(--danger)" }}>
                  {errorDetail}
                </p>
              )}
            </div>
          ) : (
            <StatusBeacon state={state} result={result} />
          )}

          {state === "done" && <FailureTypeDetail result={result} />}

          <HistoryPanel history={history} onSelect={loadFromHistory} />
        </section>
      </main>

      <footer className="max-w-6xl mx-auto px-6 pb-8">
        
      </footer>
    </div>
  );
}