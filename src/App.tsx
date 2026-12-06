import React, { useMemo, useState } from 'react';
import { FileSpreadsheet, Moon, RotateCcw, Search, Sun, Upload } from 'lucide-react';
import {
  buildSampleDataset,
  cleanTextTrace,
  labelSentiment,
  LORA_CONFIG_SUMMARY,
  LSTM_HISTORIES,
  ReviewRecord,
  SCENARIO_RESULTS,
  SENTIMENT_LABELS,
  SentimentClass,
} from './data/sentimentPipeline';

type NavTab = 'kpi' | 'compare' | 'cm' | 'explorer' | 'predict';
type ThemeId = 'terang' | 'gelap';

interface ThemeTokens {
  id: ThemeId;
  name: string;
  swatchPrimary: string;
  swatchSecondary: string;
  canvasStyle: React.CSSProperties;
  surfaceClass: string;
  surfaceStyle: React.CSSProperties;
  subSurfaceStyle: React.CSSProperties;
  borderColor: string;
  textPrimary: string;
  textMuted: string;
  accentHex: string;
  secondaryHex: string;
  accentBtnStyle: React.CSSProperties;
  navActiveText: string;
  cmRgb: string;
  isDark: boolean;
}

const THEMES: Record<ThemeId, ThemeTokens> = {
  terang: {
    id: 'terang',
    name: 'Terang',
    swatchPrimary: '#059669',
    swatchSecondary: '#ECFDF5',
    canvasStyle: {
      background: 'linear-gradient(180deg, #FFFFFF 0%, #F2FBF6 100%)',
      color: '#11221B',
    },
    surfaceClass: 'rounded-xl border',
    surfaceStyle: {
      backgroundColor: '#FFFFFF',
      borderColor: '#DCECE3',
    },
    subSurfaceStyle: {
      backgroundColor: '#F6FCF9',
      borderColor: '#E3F1E9',
    },
    borderColor: '#E5EFE9',
    textPrimary: '#11221B',
    textMuted: '#586E63',
    accentHex: '#059669',
    secondaryHex: '#B7791F',
    accentBtnStyle: {
      backgroundColor: '#059669',
      color: '#FFFFFF',
    },
    navActiveText: '#047857',
    cmRgb: '5, 150, 105',
    isDark: false,
  },
  gelap: {
    id: 'gelap',
    name: 'Gelap',
    swatchPrimary: '#34D399',
    swatchSecondary: '#111C17',
    canvasStyle: {
      background: 'linear-gradient(180deg, #0D1512 0%, #111D18 100%)',
      color: '#ECFDF5',
    },
    surfaceClass: 'rounded-xl border',
    surfaceStyle: {
      backgroundColor: '#16241E',
      borderColor: '#253830',
    },
    subSurfaceStyle: {
      backgroundColor: '#111C17',
      borderColor: '#23352D',
    },
    borderColor: '#253830',
    textPrimary: '#ECFDF5',
    textMuted: '#94A99E',
    accentHex: '#34D399',
    secondaryHex: '#FBBF24',
    accentBtnStyle: {
      backgroundColor: '#059669',
      color: '#FFFFFF',
    },
    navActiveText: '#34D399',
    cmRgb: '16, 185, 129',
    isDark: true,
  },
};

const SENTIMENT_CHART_COLOR: Record<SentimentClass, string> = {
  Positif: '#10B981',
  Netral: '#94A3B8',
  Others: '#D97706',
  Negatif: '#E11D48',
};

const PRESET_REVIEWS = [
  {
    label: 'Contoh Positif',
    text: 'Serumnya baguuus bgt!! Bikin kulit glowing, wanginya lembut, dan cepat meresap cek https://contoh.id 100%.',
  },
  {
    label: 'Contoh Negatif',
    text: 'Kecewaa parah baru 2 hari pakai langsung breakout, kulit merah gatal dan botolnya bocor pas datang!',
  },
  {
    label: 'Contoh Netral',
    text: 'Baru coba produk ini minggu ini, teksturnya standar lumayan lah semoga cocok di wajah.',
  },
  {
    label: 'Contoh Pengiriman',
    text: 'Admin toko fast respon tapi kurir ekspedisi salah antar paket dan packing dus agak penyok.',
  },
];

function downloadCsvFile(filename: string, content: string) {
  const blob = new Blob([content], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function parseCsvRecords(text: string): string[] {
  const cleanText = text.replace(/^\uFEFF/, '');
  if (!cleanText.trim()) return [];

  // Deteksi pemisah (, atau ;) dari baris pertama di luar tanda kutip
  let firstLine = '';
  let inQ = false;
  for (let i = 0; i < cleanText.length; i++) {
    const ch = cleanText[i];
    if (ch === '"') inQ = !inQ;
    if ((ch === '\n' || ch === '\r') && !inQ) break;
    firstLine += ch;
  }
  const delimiter = firstLine.split(';').length > firstLine.split(',').length ? ';' : ',';

  const rows: string[][] = [];
  let row: string[] = [];
  let cell = '';
  let inQuotes = false;

  for (let i = 0; i < cleanText.length; i++) {
    const ch = cleanText[i];
    if (ch === '"') {
      if (inQuotes && cleanText[i + 1] === '"') {
        cell += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === delimiter && !inQuotes) {
      row.push(cell.trim());
      cell = '';
    } else if ((ch === '\n' || ch === '\r') && !inQuotes) {
      if (ch === '\r' && cleanText[i + 1] === '\n') i++;
      row.push(cell.trim());
      if (row.some((c) => c.length > 0)) rows.push(row);
      row = [];
      cell = '';
    } else {
      cell += ch;
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell.trim());
    if (row.some((c) => c.length > 0)) rows.push(row);
  }

  if (rows.length < 2) return [];
  const headerCols = rows[0].map((h) => h.toLowerCase().trim());
  const ulasanIdx = headerCols.findIndex((h) =>
    ['ulasan', 'review', 'komentar', 'text', 'comment'].includes(h)
  );
  const colIdx = ulasanIdx >= 0 ? ulasanIdx : 0;

  return rows
    .slice(1)
    .map((r) => (r[colIdx] || '').trim())
    .filter((u) => u.length > 0);
}

export default function App() {
  const [themeId, setThemeId] = useState<ThemeId>('terang');
  const theme = THEMES[themeId];

  const [activeTab, setActiveTab] = useState<NavTab>('kpi');
  const [datasetRows, setDatasetRows] = useState<ReviewRecord[]>(() => buildSampleDataset());
  const [datasetLabel, setDatasetLabel] = useState<string>('Data Contoh Bawaan · 120 ulasan');
  const [isCustomCsv, setIsCustomCsv] = useState<boolean>(false);

  // Tab 2 filters
  const [expFilter, setExpFilter] = useState<string>('Semua');
  const [augFilter, setAugFilter] = useState<'Semua' | 'Non-Augmentasi' | 'Augmentasi (EDA)'>('Semua');

  // Tab 3 selectors
  const [selectedScenarioName, setSelectedScenarioName] = useState<string>('Skenario 3B: IndoBERT (Augmentasi)');
  const [lstmScenario, setLstmScenario] = useState<'Skenario 2A: LSTM (Non-Augmentasi)' | 'Skenario 2B: LSTM (Augmentasi)'>(
    'Skenario 2B: LSTM (Augmentasi)'
  );

  // Tab 4 filters
  const [selectedSentiments, setSelectedSentiments] = useState<SentimentClass[]>([...SENTIMENT_LABELS]);
  const [explorerScenario, setExplorerScenario] = useState<'Decision Tree' | 'IndoBERT'>('IndoBERT');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [currentPage, setCurrentPage] = useState<number>(1);

  // Tab 5 simulation
  const [inputReview, setInputReview] = useState<string>(PRESET_REVIEWS[0].text);
  const [predictModelChoice, setPredictModelChoice] = useState<string>('Skenario 3B: IndoBERT (Augmentasi)');
  const [showCleanSteps, setShowCleanSteps] = useState<boolean>(false);
  const [showLoraDetails, setShowLoraDetails] = useState<boolean>(false);

  const sentimentColor = (lbl: SentimentClass) => {
    if (theme.isDark) {
      return {
        Positif: '#34D399',
        Negatif: '#FB7185',
        Netral: '#CBD5E1',
        Others: '#FBBF24',
      }[lbl];
    }
    return {
      Positif: '#047857',
      Negatif: '#BE123C',
      Netral: '#475569',
      Others: '#B45309',
    }[lbl];
  };

  const handleCsvUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const buffer = reader.result as ArrayBuffer;
      if (!buffer) return;
      let content = new TextDecoder('utf-8').decode(buffer);
      if (content.includes('\uFFFD')) {
        content = new TextDecoder('windows-1252').decode(buffer);
      }
      const reviews = parseCsvRecords(content);
      if (reviews.length === 0) return;

      const parsed: ReviewRecord[] = reviews.map((ulasan, idx) => {
        const trace = cleanTextTrace(ulasan);
        const lex = labelSentiment(ulasan);
        return {
          id: `CSV-${1001 + idx}`,
          produk: 'Dataset Unggahan',
          rating: lex.label === 'Positif' ? 5 : lex.label === 'Negatif' ? 1 : 3,
          ulasan,
          ulasanClean: trace.ulasanClean,
          sentimen: lex.label,
          split: idx % 5 === 0 ? 'Test' : 'Train',
          predDt: lex.label,
          predBert: lex.label,
        };
      });
      setDatasetRows(parsed);
      setDatasetLabel(`${file.name} · ${parsed.length.toLocaleString('id-ID')} ulasan`);
      setIsCustomCsv(true);
      setCurrentPage(1);
    };
    reader.readAsArrayBuffer(file);
    e.target.value = '';
  };

  const handleResetSampleData = () => {
    setDatasetRows(buildSampleDataset());
    setDatasetLabel('Data Contoh Bawaan · 120 ulasan');
    setIsCustomCsv(false);
    setCurrentPage(1);
  };

  const kpiStats = useMemo(() => {
    const totalRaw = datasetRows.length;
    const cleanRows = datasetRows.filter((r) => r.ulasanClean.split(/\s+/).filter(Boolean).length >= 2);
    const totalClean = cleanRows.length;
    const trainRows = cleanRows.filter((r) => r.split === 'Train');
    const testRows = cleanRows.filter((r) => r.split === 'Test');

    const distClean: Record<SentimentClass, number> = { Negatif: 0, Netral: 0, Others: 0, Positif: 0 };
    const distTrainBefore: Record<SentimentClass, number> = { Negatif: 0, Netral: 0, Others: 0, Positif: 0 };

    cleanRows.forEach((r) => {
      distClean[r.sentimen] += 1;
    });
    trainRows.forEach((r) => {
      distTrainBefore[r.sentimen] += 1;
    });

    const maxTrainClass = Math.max(...Object.values(distTrainBefore), 0);
    const totalTrainBalanced = maxTrainClass * 4;

    return {
      totalRaw,
      totalClean,
      dropped: totalRaw - totalClean,
      trainCount: trainRows.length,
      testCount: testRows.length,
      distClean,
      distTrainBefore,
      maxTrainClass,
      totalTrainBalanced,
      edaAdded: totalTrainBalanced - trainRows.length,
    };
  }, [datasetRows]);

  const filteredScenarios = useMemo(() => {
    return SCENARIO_RESULTS.filter((s) => {
      if (expFilter !== 'Semua' && s.eksperimen !== expFilter) return false;
      if (augFilter !== 'Semua' && s.augmentasi !== augFilter) return false;
      return true;
    }).sort((a, b) => b.f1Macro - a.f1Macro);
  }, [expFilter, augFilter]);

  const selectedScenario = useMemo(() => {
    return SCENARIO_RESULTS.find((s) => s.name === selectedScenarioName) || SCENARIO_RESULTS[0];
  }, [selectedScenarioName]);

  const filteredReviews = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return datasetRows.filter((r) => {
      if (r.ulasanClean.split(/\s+/).filter(Boolean).length < 2) return false;
      if (!selectedSentiments.includes(r.sentimen)) return false;
      if (q) {
        return r.ulasan.toLowerCase().includes(q) || r.ulasanClean.toLowerCase().includes(q);
      }
      return true;
    });
  }, [datasetRows, selectedSentiments, searchQuery]);

  const simulationResult = useMemo(() => {
    const trace = cleanTextTrace(inputReview);
    const lex = labelSentiment(inputReview);

    const contextPos = ['nyaman', 'cerah', 'lembap', 'kenyal', 'cepat', 'meresap', 'aman', 'favorit', 'bersih', 'segar', 'ringan'];
    const contextNeg = ['perih', 'kering', 'ketarik', 'tumpah', 'menyengat', 'encer', 'parah', 'buruk', 'jelek'];
    const contextNet = ['sedang', 'cukup', 'minggu', 'pertama', 'harian', 'ukuran', 'harga', 'tahap'];
    const contextOth = ['paket', 'pengiriman', 'admin', 'retur', 'varian', 'estimasi', 'gudang', 'penyok', 'fast'];

    const tokens = inputReview.toLowerCase().replace(/[^\w\s]/g, '').split(/\s+/).filter(Boolean);
    const rawScores: Record<SentimentClass, number> = {
      Positif: lex.scores.Positif * 1.4 + tokens.filter((t) => contextPos.includes(t)).length * 0.8,
      Negatif: lex.scores.Negatif * 1.4 + tokens.filter((t) => contextNeg.includes(t)).length * 0.8,
      Netral: lex.scores.Netral * 1.1 + tokens.filter((t) => contextNet.includes(t)).length * 0.7 + 0.35,
      Others: lex.scores.Others * 1.4 + tokens.filter((t) => contextOth.includes(t)).length * 0.85,
    };

    const maxV = Math.max(...Object.values(rawScores));
    const exps: Record<SentimentClass, number> = {
      Positif: Math.exp(rawScores.Positif - maxV),
      Negatif: Math.exp(rawScores.Negatif - maxV),
      Netral: Math.exp(rawScores.Netral - maxV),
      Others: Math.exp(rawScores.Others - maxV),
    };
    const sumExp = Object.values(exps).reduce((a, b) => a + b, 0);
    const probs: Record<SentimentClass, number> = {
      Positif: exps.Positif / sumExp,
      Negatif: exps.Negatif / sumExp,
      Netral: exps.Netral / sumExp,
      Others: exps.Others / sumExp,
    };
    const predictedLabel = (Object.keys(probs) as SentimentClass[]).reduce((a, b) =>
      probs[a] >= probs[b] ? a : b
    );

    return { trace, lex, probs, predictedLabel };
  }, [inputReview]);

  const handleExportFilteredCsv = () => {
    const header = ['ID', 'Ulasan', 'Ulasan_Clean', 'Sentimen', 'Prediksi'].join(',');
    const lines = filteredReviews.map((r) => {
      const pred = explorerScenario === 'IndoBERT' ? r.predBert : r.predDt;
      const esc = (v: string | number) => `"${String(v).replace(/"/g, '""')}"`;
      return [esc(r.id), esc(r.ulasan), esc(r.ulasanClean), esc(r.sentimen), esc(pred)].join(',');
    });
    downloadCsvFile('hasil_filter_sentimen_ulasan.csv', [header, ...lines].join('\n'));
  };

  const navItems: Array<{ id: NavTab; label: string }> = [
    { id: 'kpi', label: 'Ringkasan' },
    { id: 'compare', label: 'Perbandingan' },
    { id: 'cm', label: 'Evaluasi' },
    { id: 'explorer', label: 'Ulasan' },
    { id: 'predict', label: 'Uji Kalimat' },
  ];

  const inputStyle: React.CSSProperties = {
    backgroundColor: theme.isDark ? '#0D1512' : '#FFFFFF',
    borderColor: theme.borderColor,
    color: theme.textPrimary,
  };

  return (
    <div className="min-h-screen transition-colors duration-200" style={theme.canvasStyle}>
      {/* Top Bar 3-Zona Bersih */}
      <header
        className="border-b sticky top-0 z-20 backdrop-blur-sm"
        style={{
          backgroundColor: theme.isDark ? 'rgba(13, 21, 18, 0.92)' : 'rgba(255, 255, 255, 0.92)',
          borderColor: theme.borderColor,
        }}
      >
        <div className="max-w-[1160px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          {/* Zone 1: Brand dengan emblem geometris Islami minimalis */}
          <div className="flex items-center gap-2.5 shrink-0">
            <IslamicOctagramMark accent={theme.accentHex} gold={theme.secondaryHex} />
            <span className="text-base font-semibold tracking-tight whitespace-nowrap">
              Sentimen Ulasan
            </span>
          </div>

          {/* Zone 2: Navigasi 5 menu ringkas */}
          <nav className="hidden md:flex items-center gap-6">
            {navItems.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActiveTab(item.id)}
                  className="relative py-2 text-sm font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  style={{ color: active ? theme.navActiveText : theme.textMuted }}
                >
                  {item.label}
                  {active && (
                    <span
                      className="absolute left-0 right-0 bottom-0 h-0.5 rounded-full"
                      style={{ backgroundColor: theme.accentHex }}
                    />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: Tombol Tema (Terang/Gelap) & Unggah CSV */}
          <div className="flex items-center gap-2.5 shrink-0">
            <button
              onClick={() => setThemeId((prev) => (prev === 'terang' ? 'gelap' : 'terang'))}
              title={themeId === 'terang' ? 'Ubah ke Tema Gelap' : 'Ubah ke Tema Terang'}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border text-xs font-medium cursor-pointer transition-colors whitespace-nowrap shrink-0"
              style={{
                backgroundColor: theme.surfaceStyle.backgroundColor,
                borderColor: theme.borderColor,
                color: theme.textPrimary,
              }}
            >
              {themeId === 'terang' ? (
                <>
                  <Moon className="w-3.5 h-3.5" />
                  <span>Gelap</span>
                </>
              ) : (
                <>
                  <Sun className="w-3.5 h-3.5" />
                  <span>Terang</span>
                </>
              )}
            </button>

            <label
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-medium cursor-pointer transition-opacity hover:opacity-90 whitespace-nowrap shrink-0"
              style={theme.accentBtnStyle}
            >
              <Upload className="w-3.5 h-3.5" />
              <span>Unggah CSV</span>
              <input type="file" accept=".csv" onChange={handleCsvUpload} className="hidden" />
            </label>
          </div>
        </div>

        {/* Navigasi Mobile */}
        <div
          className="md:hidden px-6 pb-2.5 flex items-center gap-4 overflow-x-auto border-t"
          style={{ borderColor: theme.borderColor }}
        >
          {navItems.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className="pt-2 text-xs font-medium whitespace-nowrap shrink-0"
                style={{ color: active ? theme.navActiveText : theme.textMuted }}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </header>

      {/* Main Container */}
      <main className="max-w-[1160px] mx-auto px-6 py-7 space-y-6">
        {/* Info Dataset Ringkas */}
        <div className="flex flex-wrap items-center justify-between gap-3 text-xs" style={{ color: theme.textMuted }}>
          <div>
            <span>{datasetLabel}</span>
            <span className="mx-2" aria-hidden="true">·</span>
            <span>4 Kelas Sentimen</span>
          </div>
          {isCustomCsv && (
            <button
              onClick={handleResetSampleData}
              className="inline-flex items-center gap-1.5 font-medium hover:underline cursor-pointer"
              style={{ color: theme.accentHex }}
            >
              <RotateCcw className="w-3 h-3" />
              <span>Kembali ke Data Contoh</span>
            </button>
          )}
        </div>

        {/* ============================================================== */}
        {/* TAB 1: RINGKASAN                                               */}
        {/* ============================================================== */}
        {activeTab === 'kpi' && (
          <div className="space-y-6">
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              <MetricBox
                label="Total Ulasan"
                value={kpiStats.totalRaw.toLocaleString('id-ID')}
                note="Data awal terbaca"
                theme={theme}
              />
              <MetricBox
                label="Ulasan Valid"
                value={kpiStats.totalClean.toLocaleString('id-ID')}
                note={`${kpiStats.dropped} ulasan pendek disaring`}
                theme={theme}
              />
              <MetricBox
                label="Latih / Uji (80:20)"
                value={`${kpiStats.trainCount} / ${kpiStats.testCount}`}
                note="Stratified split"
                theme={theme}
              />
              <MetricBox
                label="Setelah Balancing EDA"
                value={kpiStats.totalTrainBalanced.toLocaleString('id-ID')}
                note={`+${kpiStats.edaAdded} sampel penyeimbang`}
                accentValue
                theme={theme}
              />
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <section className={`lg:col-span-5 p-6 ${theme.surfaceClass}`} style={theme.surfaceStyle}>
                <h2 className="text-sm font-semibold">Proporsi Sentimen Ulasan</h2>
                <p className="text-xs mt-1" style={{ color: theme.textMuted }}>
                  Sebaran 4 kategori hasil pelabelan otomatis
                </p>

                <div className="mt-6 flex flex-col sm:flex-row items-center gap-6">
                  <DonutChart counts={kpiStats.distClean} total={kpiStats.totalClean} theme={theme} />
                  <div className="flex-1 w-full space-y-3">
                    {SENTIMENT_LABELS.map((lbl) => {
                      const cnt = kpiStats.distClean[lbl];
                      const pct = kpiStats.totalClean > 0 ? (cnt / kpiStats.totalClean) * 100 : 0;
                      return (
                        <div
                          key={lbl}
                          className="flex items-center justify-between text-xs pb-2 border-b"
                          style={{ borderColor: theme.borderColor }}
                        >
                          <span className="flex items-center gap-2 font-medium">
                            <span
                              className="w-2.5 h-2.5 rounded-sm inline-block"
                              style={{ backgroundColor: SENTIMENT_CHART_COLOR[lbl] }}
                            />
                            {lbl}
                          </span>
                          <span className="font-mono tabular-nums" style={{ color: theme.textMuted }}>
                            {cnt} ({pct.toFixed(1)}%)
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </section>

              <section className={`lg:col-span-7 p-6 ${theme.surfaceClass}`} style={theme.surfaceStyle}>
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="text-sm font-semibold">Penyeimbangan Data Latih (EDA)</h2>
                    <p className="text-xs mt-1" style={{ color: theme.textMuted }}>
                      Perbandingan jumlah sampel sebelum dan sesudah penyeimbangan kelas
                    </p>
                  </div>
                  <div className="flex items-center gap-4 text-xs" style={{ color: theme.textMuted }}>
                    <span className="flex items-center gap-1.5">
                      <span
                        className="w-2.5 h-2.5 rounded-sm inline-block"
                        style={{ backgroundColor: theme.secondaryHex }}
                      />
                      Sebelum
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span
                        className="w-2.5 h-2.5 rounded-sm inline-block"
                        style={{ backgroundColor: theme.accentHex }}
                      />
                      Sesudah EDA
                    </span>
                  </div>
                </div>

                <div className="mt-6 space-y-4">
                  {SENTIMENT_LABELS.map((lbl) => {
                    const beforeVal = kpiStats.distTrainBefore[lbl];
                    const afterVal = kpiStats.maxTrainClass;
                    const maxRef = Math.max(afterVal, 1);
                    return (
                      <div key={lbl} className="space-y-1.5">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-medium">{lbl}</span>
                          <span className="font-mono tabular-nums" style={{ color: theme.textMuted }}>
                            {beforeVal} → {afterVal}
                          </span>
                        </div>
                        <div className="space-y-1">
                          <div
                            className="h-2 rounded-full overflow-hidden"
                            style={{ backgroundColor: theme.subSurfaceStyle.backgroundColor }}
                          >
                            <div
                              className="h-full rounded-full"
                              style={{
                                width: `${(beforeVal / maxRef) * 100}%`,
                                backgroundColor: theme.secondaryHex,
                                opacity: 0.78,
                              }}
                            />
                          </div>
                          <div
                            className="h-2 rounded-full overflow-hidden"
                            style={{ backgroundColor: theme.subSurfaceStyle.backgroundColor }}
                          >
                            <div
                              className="h-full rounded-full"
                              style={{
                                width: `${(afterVal / maxRef) * 100}%`,
                                backgroundColor: theme.accentHex,
                              }}
                            />
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </section>
            </div>
          </div>
        )}

        {/* ============================================================== */}
        {/* TAB 2: PERBANDINGAN                                            */}
        {/* ============================================================== */}
        {activeTab === 'compare' && (
          <div className="space-y-6">
            <div
              className={`p-4 flex flex-wrap items-center justify-between gap-4 ${theme.surfaceClass}`}
              style={theme.surfaceStyle}
            >
              <div className="flex flex-wrap items-center gap-3">
                <select
                  value={expFilter}
                  onChange={(e) => setExpFilter(e.target.value)}
                  className="px-3 py-1.5 text-xs border rounded-lg"
                  style={inputStyle}
                >
                  <option value="Semua">Semua Eksperimen</option>
                  <option value="Eksperimen 1: Decision Tree">Decision Tree</option>
                  <option value="Eksperimen 2: Bidirectional LSTM">Bidirectional LSTM</option>
                  <option value="Eksperimen 2: LSTM Keras Tuner">LSTM Keras Tuner</option>
                  <option value="Eksperimen 3: IndoBERT">IndoBERT</option>
                  <option value="Eksperimen 4: IndoBERT + LoRA">IndoBERT + LoRA (PEFT)</option>
                </select>

                <div
                  className="flex items-center gap-1 p-1 rounded-lg border"
                  style={theme.subSurfaceStyle}
                >
                  {(['Semua', 'Non-Augmentasi', 'Augmentasi (EDA)'] as const).map((opt) => {
                    const active = augFilter === opt;
                    return (
                      <button
                        key={opt}
                        onClick={() => setAugFilter(opt)}
                        className="px-2.5 py-1 text-xs rounded-md transition-colors whitespace-nowrap cursor-pointer"
                        style={{
                          backgroundColor: active ? theme.surfaceStyle.backgroundColor : 'transparent',
                          color: active ? theme.textPrimary : theme.textMuted,
                          fontWeight: active ? 600 : 400,
                        }}
                      >
                        {opt}
                      </button>
                    );
                  })}
                </div>
              </div>

              {filteredScenarios[0] && (
                <div className="text-xs">
                  <span style={{ color: theme.textMuted }}>Terbaik: </span>
                  <span className="font-semibold">{filteredScenarios[0].name}</span>
                  <span className="mx-1.5" aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums font-semibold" style={{ color: theme.accentHex }}>
                    F1 {(filteredScenarios[0].f1Macro * 100).toFixed(1)}%
                  </span>
                </div>
              )}
            </div>

            <section className={`p-6 ${theme.surfaceClass}`} style={theme.surfaceStyle}>
              <h2 className="text-sm font-semibold mb-5">Perbandingan Skor F1 &amp; Akurasi</h2>
              <div className="space-y-3.5">
                {filteredScenarios.map((sc) => (
                  <div key={sc.name} className="grid grid-cols-1 md:grid-cols-12 items-center gap-3 text-xs">
                    <div className="md:col-span-4 font-medium truncate" title={sc.name}>
                      {sc.name}
                    </div>
                    <div className="md:col-span-6 flex items-center gap-3">
                      <div
                        className="flex-1 h-2.5 rounded-full overflow-hidden"
                        style={{ backgroundColor: theme.subSurfaceStyle.backgroundColor }}
                      >
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${sc.f1Macro * 100}%`,
                            backgroundColor:
                              sc.augmentasi === 'Augmentasi (EDA)' ? theme.accentHex : theme.secondaryHex,
                          }}
                        />
                      </div>
                      <span className="w-12 text-right font-mono tabular-nums font-medium">
                        {(sc.f1Macro * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="md:col-span-2 text-right font-mono tabular-nums" style={{ color: theme.textMuted }}>
                      Akurasi {(sc.accuracy * 100).toFixed(1)}%
                    </div>
                  </div>
                ))}
              </div>
            </section>

            <section className={`overflow-hidden ${theme.surfaceClass}`} style={theme.surfaceStyle}>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b" style={{ ...theme.subSurfaceStyle, color: theme.textMuted }}>
                      <th className="py-3 px-5 font-semibold">Nama Model</th>
                      <th className="py-3 px-5 font-semibold">Kondisi Data</th>
                      <th className="py-3 px-5 font-semibold text-right">Accuracy</th>
                      <th className="py-3 px-5 font-semibold text-right">Precision</th>
                      <th className="py-3 px-5 font-semibold text-right">Recall</th>
                      <th className="py-3 px-5 font-semibold text-right">F1-Score</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredScenarios.map((sc) => (
                      <tr key={sc.name} className="border-b last:border-b-0" style={{ borderColor: theme.borderColor }}>
                        <td className="py-3 px-5 font-medium whitespace-nowrap">{sc.name}</td>
                        <td className="py-3 px-5 whitespace-nowrap" style={{ color: theme.textMuted }}>
                          {sc.augmentasi}
                        </td>
                        <td className="py-3 px-5 text-right font-mono tabular-nums">
                          {(sc.accuracy * 100).toFixed(1)}%
                        </td>
                        <td className="py-3 px-5 text-right font-mono tabular-nums" style={{ color: theme.textMuted }}>
                          {(sc.precisionMacro * 100).toFixed(1)}%
                        </td>
                        <td className="py-3 px-5 text-right font-mono tabular-nums" style={{ color: theme.textMuted }}>
                          {(sc.recallMacro * 100).toFixed(1)}%
                        </td>
                        <td
                          className="py-3 px-5 text-right font-mono tabular-nums font-semibold"
                          style={{ color: theme.accentHex }}
                        >
                          {(sc.f1Macro * 100).toFixed(1)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            <section className={`p-5 ${theme.surfaceClass}`} style={theme.surfaceStyle}>
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-sm font-semibold">Ringkasan Efisiensi IndoBERT + LoRA (PEFT)</h3>
                  <p className="text-xs mt-1" style={{ color: theme.textMuted }}>
                    Fine-tuning ringan pada modul attention ({LORA_CONFIG_SUMMARY.targetModules.join(', ')}) dengan{' '}
                    <span className="font-mono">{LORA_CONFIG_SUMMARY.trainableParams}</span>
                  </p>
                </div>
                <button
                  onClick={() => setShowLoraDetails((v) => !v)}
                  className="text-xs font-medium hover:underline cursor-pointer"
                  style={{ color: theme.accentHex }}
                >
                  {showLoraDetails ? 'Sembunyikan rincian LoRA' : 'Lihat rincian parameter & loss LoRA'}
                </button>
              </div>

              {showLoraDetails && (
                <div className="mt-5 pt-5 border-t grid grid-cols-1 lg:grid-cols-12 gap-6" style={{ borderColor: theme.borderColor }}>
                  <div className="lg:col-span-6 space-y-2 text-xs">
                    <div className="font-semibold mb-2">Konfigurasi PEFT LoraConfig</div>
                    {[
                      ['Model Dasar', LORA_CONFIG_SUMMARY.baseModel],
                      ['Skenario Data', `${LORA_CONFIG_SUMMARY.skenarioData} (${LORA_CONFIG_SUMMARY.subsetSize.toLocaleString('id-ID')} latih)`],
                      ['Rank (r) / Alpha', `r = ${LORA_CONFIG_SUMMARY.r}, lora_alpha = ${LORA_CONFIG_SUMMARY.loraAlpha}`],
                      ['Dropout & Target', `dropout = ${LORA_CONFIG_SUMMARY.loraDropout} · [${LORA_CONFIG_SUMMARY.targetModules.join(', ')}]`],
                      ['Optimizer & Epoch', `${LORA_CONFIG_SUMMARY.learningRate} · ${LORA_CONFIG_SUMMARY.epochs} Epoch`],
                    ].map(([k, v]) => (
                      <div
                        key={k}
                        className="flex items-center justify-between gap-4 py-1.5 border-b last:border-b-0"
                        style={{ borderColor: theme.borderColor }}
                      >
                        <span style={{ color: theme.textMuted }}>{k}</span>
                        <span className="font-mono text-right">{v}</span>
                      </div>
                    ))}
                  </div>

                  <div className="lg:col-span-6">
                    <div className="text-xs font-semibold mb-2">Perbandingan Training Loss per Epoch</div>
                    <div className="overflow-x-auto border rounded-lg" style={{ borderColor: theme.borderColor }}>
                      <table className="w-full text-left border-collapse text-xs">
                        <thead>
                          <tr className="border-b" style={{ ...theme.subSurfaceStyle, color: theme.textMuted }}>
                            <th className="py-2 px-3 font-semibold">Epoch</th>
                            <th className="py-2 px-3 font-semibold text-right">IndoBERT 3A</th>
                            <th className="py-2 px-3 font-semibold text-right">IndoBERT 3B</th>
                            <th className="py-2 px-3 font-semibold text-right">LoRA 4A</th>
                            <th className="py-2 px-3 font-semibold text-right">LoRA 4B</th>
                          </tr>
                        </thead>
                        <tbody>
                          {LORA_CONFIG_SUMMARY.epochLosses.map((row) => (
                            <tr key={row.epoch} className="border-b last:border-b-0" style={{ borderColor: theme.borderColor }}>
                              <td className="py-2 px-3 font-mono tabular-nums">Epoch {row.epoch}</td>
                              <td className="py-2 px-3 text-right font-mono tabular-nums" style={{ color: theme.textMuted }}>
                                {row.full3A.toFixed(4)}
                              </td>
                              <td className="py-2 px-3 text-right font-mono tabular-nums" style={{ color: theme.textMuted }}>
                                {row.full3B.toFixed(4)}
                              </td>
                              <td className="py-2 px-3 text-right font-mono tabular-nums" style={{ color: theme.secondaryHex }}>
                                {row.lora4A.toFixed(4)}
                              </td>
                              <td className="py-2 px-3 text-right font-mono tabular-nums font-semibold" style={{ color: theme.accentHex }}>
                                {row.lora4B.toFixed(4)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}
            </section>
          </div>
        )}

        {/* ============================================================== */}
        {/* TAB 3: EVALUASI (CONFUSION MATRIX & KURVA LSTM)                */}
        {/* ============================================================== */}
        {activeTab === 'cm' && (
          <div className="space-y-6">
            <div
              className={`p-5 flex flex-wrap items-center justify-between gap-4 ${theme.surfaceClass}`}
              style={theme.surfaceStyle}
            >
              <div>
                <label className="block text-xs mb-1" style={{ color: theme.textMuted }}>
                  Pilih Model untuk Dievaluasi
                </label>
                <select
                  value={selectedScenarioName}
                  onChange={(e) => setSelectedScenarioName(e.target.value)}
                  className="px-3 py-2 text-xs border rounded-lg font-medium"
                  style={inputStyle}
                >
                  {SCENARIO_RESULTS.map((s) => (
                    <option key={s.name} value={s.name}>
                      {s.name}
                    </option>
                  ))}
                </select>
              </div>

              <div className="flex items-center gap-8 text-xs">
                <div>
                  <div style={{ color: theme.textMuted }}>Accuracy</div>
                  <div className="text-xl font-bold font-mono tabular-nums mt-0.5">
                    {(selectedScenario.accuracy * 100).toFixed(1)}%
                  </div>
                </div>
                <div>
                  <div style={{ color: theme.textMuted }}>F1-Score (Macro)</div>
                  <div className="text-xl font-bold font-mono tabular-nums mt-0.5" style={{ color: theme.accentHex }}>
                    {(selectedScenario.f1Macro * 100).toFixed(1)}%
                  </div>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <section className={`lg:col-span-6 p-6 ${theme.surfaceClass}`} style={theme.surfaceStyle}>
                <h2 className="text-sm font-semibold">Confusion Matrix</h2>
                <p className="text-xs mt-1" style={{ color: theme.textMuted }}>
                  Diagonal utama menunjukkan jumlah prediksi model yang tepat
                </p>

                <div className="mt-5 overflow-x-auto">
                  <table className="w-full border-collapse text-xs text-center">
                    <thead>
                      <tr>
                        <th className="p-2 text-left font-medium" style={{ color: theme.textMuted }}>
                          Asli \ Tebakan
                        </th>
                        {SENTIMENT_LABELS.map((colLbl) => (
                          <th key={colLbl} className="p-2 font-semibold">
                            {colLbl}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {selectedScenario.confusionMatrix.map((row, rIdx) => {
                        const maxVal = Math.max(...selectedScenario.confusionMatrix.flat());
                        return (
                          <tr key={SENTIMENT_LABELS[rIdx]}>
                            <td className="p-2 text-left font-semibold whitespace-nowrap">
                              {SENTIMENT_LABELS[rIdx]}
                            </td>
                            {row.map((val, cIdx) => {
                              const ratio = maxVal > 0 ? val / maxVal : 0;
                              const bgAlpha = 0.08 + ratio * 0.78;
                              const useLightText = bgAlpha > 0.48 || theme.isDark;
                              return (
                                <td
                                  key={cIdx}
                                  className="p-3 border border-transparent font-mono tabular-nums font-medium rounded-md"
                                  style={{
                                    backgroundColor: `rgba(${theme.cmRgb}, ${bgAlpha.toFixed(2)})`,
                                    color: useLightText ? '#FFFFFF' : theme.textPrimary,
                                  }}
                                >
                                  {val}
                                </td>
                              );
                            })}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className={`lg:col-span-6 p-6 ${theme.surfaceClass}`} style={theme.surfaceStyle}>
                <h2 className="text-sm font-semibold">Ketepatan per Kelas</h2>
                <p className="text-xs mt-1" style={{ color: theme.textMuted }}>
                  Performa model pada masing-masing sentimen
                </p>

                <div className="mt-5 overflow-x-auto">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead>
                      <tr className="border-b" style={{ ...theme.subSurfaceStyle, color: theme.textMuted }}>
                        <th className="py-2.5 px-3 font-semibold">Kelas</th>
                        <th className="py-2.5 px-3 font-semibold text-right">Precision</th>
                        <th className="py-2.5 px-3 font-semibold text-right">Recall</th>
                        <th className="py-2.5 px-3 font-semibold text-right">F1-Score</th>
                      </tr>
                    </thead>
                    <tbody>
                      {SENTIMENT_LABELS.map((lbl, idx) => {
                        const cm = selectedScenario.confusionMatrix;
                        const tp = cm[idx][idx];
                        const colSum = cm.reduce((s, r) => s + r[idx], 0);
                        const rowSum = cm[idx].reduce((a, b) => a + b, 0);
                        const p = colSum > 0 ? tp / colSum : 0;
                        const r = rowSum > 0 ? tp / rowSum : 0;
                        const f1 = p + r > 0 ? (2 * p * r) / (p + r) : 0;
                        return (
                          <tr key={lbl} className="border-b last:border-b-0" style={{ borderColor: theme.borderColor }}>
                            <td className="py-3 px-3 font-semibold" style={{ color: sentimentColor(lbl) }}>
                              {lbl}
                            </td>
                            <td className="py-3 px-3 text-right font-mono tabular-nums">{(p * 100).toFixed(1)}%</td>
                            <td className="py-3 px-3 text-right font-mono tabular-nums">{(r * 100).toFixed(1)}%</td>
                            <td className="py-3 px-3 text-right font-mono tabular-nums font-semibold">
                              {(f1 * 100).toFixed(1)}%
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </section>
            </div>

            <section className={`p-6 space-y-4 ${theme.surfaceClass}`} style={theme.surfaceStyle}>
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h2 className="text-sm font-semibold">Kurva Belajar Model LSTM</h2>
                  <p className="text-xs mt-1" style={{ color: theme.textMuted }}>
                    Perbandingan proses belajar data latih dan data validasi per epoch
                  </p>
                </div>
                <div className="flex items-center gap-1 p-1 rounded-lg border" style={theme.subSurfaceStyle}>
                  {(['Skenario 2A: LSTM (Non-Augmentasi)', 'Skenario 2B: LSTM (Augmentasi)'] as const).map((sc) => {
                    const active = lstmScenario === sc;
                    return (
                      <button
                        key={sc}
                        onClick={() => setLstmScenario(sc)}
                        className="px-3 py-1.5 text-xs rounded-md transition-colors whitespace-nowrap cursor-pointer"
                        style={{
                          backgroundColor: active ? theme.surfaceStyle.backgroundColor : 'transparent',
                          color: active ? theme.textPrimary : theme.textMuted,
                          fontWeight: active ? 600 : 400,
                        }}
                      >
                        {sc.replace('Skenario 2A: ', '').replace('Skenario 2B: ', '')}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <LineChartCard
                  title="Akurasi per Epoch"
                  epochs={LSTM_HISTORIES[lstmScenario].epochs}
                  seriesA={LSTM_HISTORIES[lstmScenario].accuracy}
                  seriesB={LSTM_HISTORIES[lstmScenario].valAccuracy}
                  labelA="Latih"
                  labelB="Validasi"
                  colorA={theme.accentHex}
                  colorB={theme.secondaryHex}
                  minY={0.45}
                  maxY={1.0}
                  bestEpoch={LSTM_HISTORIES[lstmScenario].earlyStopEpoch}
                  theme={theme}
                />
                <LineChartCard
                  title="Loss per Epoch"
                  epochs={LSTM_HISTORIES[lstmScenario].epochs}
                  seriesA={LSTM_HISTORIES[lstmScenario].loss}
                  seriesB={LSTM_HISTORIES[lstmScenario].valLoss}
                  labelA="Latih"
                  labelB="Validasi"
                  colorA="#E11D48"
                  colorB={theme.secondaryHex}
                  minY={0.2}
                  maxY={1.3}
                  bestEpoch={LSTM_HISTORIES[lstmScenario].earlyStopEpoch}
                  theme={theme}
                />
              </div>
            </section>
          </div>
        )}

        {/* ============================================================== */}
        {/* TAB 4: ULASAN                                                  */}
        {/* ============================================================== */}
        {activeTab === 'explorer' && (
          <div className="space-y-5">
            <div className={`p-4 flex flex-wrap items-end gap-4 ${theme.surfaceClass}`} style={theme.surfaceStyle}>
              <div className="flex-1 min-w-[200px]">
                <label className="block text-xs mb-1" style={{ color: theme.textMuted }}>
                  Cari Kata Kunci
                </label>
                <div className="relative">
                  <Search
                    className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2"
                    style={{ color: theme.textMuted }}
                  />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => {
                      setSearchQuery(e.target.value);
                      setCurrentPage(1);
                    }}
                    placeholder="Contoh: glowing, bocor, kurir..."
                    className="w-full pl-8 pr-3 py-1.5 text-xs border rounded-lg"
                    style={inputStyle}
                  />
                </div>
              </div>

              <div>
                <label className="block text-xs mb-1" style={{ color: theme.textMuted }}>
                  Sentimen
                </label>
                <div className="flex items-center gap-1 p-1 rounded-lg border" style={theme.subSurfaceStyle}>
                  {SENTIMENT_LABELS.map((lbl) => {
                    const active = selectedSentiments.includes(lbl);
                    return (
                      <button
                        key={lbl}
                        onClick={() => {
                          setSelectedSentiments((prev) =>
                            prev.includes(lbl) ? prev.filter((x) => x !== lbl) : [...prev, lbl]
                          );
                          setCurrentPage(1);
                        }}
                        className="px-2.5 py-1 text-xs rounded-md transition-colors whitespace-nowrap cursor-pointer"
                        style={{
                          backgroundColor: active ? theme.surfaceStyle.backgroundColor : 'transparent',
                          color: active ? theme.textPrimary : theme.textMuted,
                          fontWeight: active ? 600 : 400,
                        }}
                      >
                        {lbl}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div>
                <label className="block text-xs mb-1" style={{ color: theme.textMuted }}>
                  Model Pembanding
                </label>
                <select
                  value={explorerScenario}
                  onChange={(e) => setExplorerScenario(e.target.value as 'Decision Tree' | 'IndoBERT')}
                  className="px-3 py-1.5 text-xs border rounded-lg"
                  style={inputStyle}
                >
                  <option value="IndoBERT">IndoBERT</option>
                  <option value="Decision Tree">Decision Tree</option>
                </select>
              </div>

              <button
                onClick={handleExportFilteredCsv}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-medium cursor-pointer transition-opacity hover:opacity-90 whitespace-nowrap shrink-0"
                style={theme.accentBtnStyle}
              >
                <FileSpreadsheet className="w-3.5 h-3.5" />
                <span>Unduh CSV ({filteredReviews.length})</span>
              </button>
            </div>

            <section className={`overflow-hidden ${theme.surfaceClass}`} style={theme.surfaceStyle}>
              <div className="overflow-x-auto max-h-[500px]">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b sticky top-0" style={{ ...theme.subSurfaceStyle, color: theme.textMuted }}>
                      <th className="py-3 px-5 font-semibold">ID</th>
                      <th className="py-3 px-5 font-semibold">Ulasan Asli</th>
                      <th className="py-3 px-5 font-semibold">Teks Bersih</th>
                      <th className="py-3 px-5 font-semibold">Label</th>
                      <th className="py-3 px-5 font-semibold">Prediksi</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredReviews.length === 0 ? (
                      <tr>
                        <td colSpan={5} className="py-10 text-center" style={{ color: theme.textMuted }}>
                          Tidak ada ulasan yang cocok dengan filter Anda.
                        </td>
                      </tr>
                    ) : (
                      filteredReviews
                        .slice((currentPage - 1) * 50, currentPage * 50)
                        .map((row) => {
                          const pred = explorerScenario === 'IndoBERT' ? row.predBert : row.predDt;
                          return (
                            <tr
                              key={row.id}
                              className="border-b last:border-b-0 align-top"
                              style={{ borderColor: theme.borderColor }}
                            >
                              <td className="py-3 px-5 font-mono tabular-nums whitespace-nowrap" style={{ color: theme.textMuted }}>
                                {row.id}
                              </td>
                              <td className="py-3 px-5 max-w-md">{row.ulasan}</td>
                              <td className="py-3 px-5 font-mono text-[11px] max-w-sm" style={{ color: theme.textMuted }}>
                                {row.ulasanClean}
                              </td>
                              <td className="py-3 px-5 font-semibold whitespace-nowrap" style={{ color: sentimentColor(row.sentimen) }}>
                                {row.sentimen}
                              </td>
                              <td className="py-3 px-5 font-semibold whitespace-nowrap" style={{ color: sentimentColor(pred) }}>
                                {pred}
                              </td>
                            </tr>
                          );
                        })
                    )}
                  </tbody>
                </table>
              </div>

              {filteredReviews.length > 50 && (
                <div
                  className="px-5 py-3 border-t flex items-center justify-between text-xs"
                  style={{ borderColor: theme.borderColor, color: theme.textMuted }}
                >
                  <span className="tabular-nums">
                    Halaman {currentPage} dari {Math.ceil(filteredReviews.length / 50)} · Total{' '}
                    {filteredReviews.length.toLocaleString('id-ID')} ulasan
                  </span>
                  <div className="flex items-center gap-2">
                    <button
                      disabled={currentPage <= 1}
                      onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
                      className="px-3 py-1 rounded border disabled:opacity-40 cursor-pointer"
                      style={{ borderColor: theme.borderColor, color: theme.textPrimary }}
                    >
                      Sebelumnya
                    </button>
                    <button
                      disabled={currentPage >= Math.ceil(filteredReviews.length / 50)}
                      onClick={() =>
                        setCurrentPage((p) => Math.min(Math.ceil(filteredReviews.length / 50), p + 1))
                      }
                      className="px-3 py-1 rounded border disabled:opacity-40 cursor-pointer"
                      style={{ borderColor: theme.borderColor, color: theme.textPrimary }}
                    >
                      Berikutnya
                    </button>
                  </div>
                </div>
              )}
            </section>
          </div>
        )}

        {/* ============================================================== */}
        {/* TAB 5: UJI KALIMAT                                             */}
        {/* ============================================================== */}
        {activeTab === 'predict' && (
          <div className="space-y-6">
            <section className={`p-6 space-y-4 ${theme.surfaceClass}`} style={theme.surfaceStyle}>
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-sm font-semibold">Uji Coba Prediksi Kalimat Baru</h2>
                  <p className="text-xs mt-1" style={{ color: theme.textMuted }}>
                    Tulis ulasan produk untuk melihat hasil pembersihan teks dan prediksi sentimen
                  </p>
                </div>
                <div className="flex flex-wrap gap-2">
                  {PRESET_REVIEWS.map((p) => (
                    <button
                      key={p.label}
                      onClick={() => setInputReview(p.text)}
                      className="px-3 py-1.5 text-xs rounded-lg border transition-colors cursor-pointer whitespace-nowrap"
                      style={{ ...theme.subSurfaceStyle, color: theme.textPrimary }}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
              </div>

              <textarea
                value={inputReview}
                onChange={(e) => setInputReview(e.target.value)}
                rows={3}
                placeholder="Tulis ulasan produk di sini..."
                className="w-full p-3.5 text-sm border rounded-xl focus:outline-none"
                style={inputStyle}
              />

              <div className="flex flex-wrap items-center gap-3">
                <label className="text-xs" style={{ color: theme.textMuted }}>
                  Model:
                </label>
                <select
                  value={predictModelChoice}
                  onChange={(e) => setPredictModelChoice(e.target.value)}
                  className="px-3 py-1.5 text-xs border rounded-lg"
                  style={inputStyle}
                >
                  {SCENARIO_RESULTS.map((s) => (
                    <option key={s.name} value={s.name}>
                      {s.name}
                    </option>
                  ))}
                </select>
              </div>
            </section>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <section className={`lg:col-span-5 p-6 space-y-4 ${theme.surfaceClass}`} style={theme.surfaceStyle}>
                <div>
                  <div className="text-xs" style={{ color: theme.textMuted }}>
                    Hasil Tebakan Sentimen
                  </div>
                  <div
                    className="text-3xl font-bold mt-1"
                    style={{ color: sentimentColor(simulationResult.predictedLabel) }}
                  >
                    {simulationResult.predictedLabel}
                  </div>
                </div>
                <div className="p-3.5 rounded-lg border text-xs" style={theme.subSurfaceStyle}>
                  <div style={{ color: theme.textMuted }}>Teks Bersih (Ulasan_Clean):</div>
                  <div className="font-mono font-medium mt-1 break-words">
                    {simulationResult.trace.ulasanClean || '(kosong)'}
                  </div>
                </div>
              </section>

              <section className={`lg:col-span-7 p-6 space-y-3.5 ${theme.surfaceClass}`} style={theme.surfaceStyle}>
                <h3 className="text-sm font-semibold">Tingkat Keyakinan per Kelas</h3>
                {SENTIMENT_LABELS.map((lbl) => {
                  const prob = simulationResult.probs[lbl];
                  return (
                    <div key={lbl} className="space-y-1">
                      <div className="flex justify-between text-xs">
                        <span className="font-medium">{lbl}</span>
                        <span className="font-mono tabular-nums">{(prob * 100).toFixed(0)}%</span>
                      </div>
                      <div
                        className="h-2 rounded-full overflow-hidden"
                        style={{ backgroundColor: theme.subSurfaceStyle.backgroundColor }}
                      >
                        <div
                          className="h-full rounded-full transition-all"
                          style={{ width: `${prob * 100}%`, backgroundColor: SENTIMENT_CHART_COLOR[lbl] }}
                        />
                      </div>
                    </div>
                  );
                })}

                <button
                  onClick={() => setShowCleanSteps((v) => !v)}
                  className="pt-2 text-xs font-medium hover:underline cursor-pointer"
                  style={{ color: theme.accentHex }}
                >
                  {showCleanSteps ? 'Sembunyikan rincian pembersihan' : 'Lihat rincian pembersihan teks'}
                </button>

                {showCleanSteps && (
                  <div className="pt-3 border-t text-xs space-y-1.5" style={{ borderColor: theme.borderColor }}>
                    <div>
                      <span style={{ color: theme.textMuted }}>Tanda baca &amp; angka dihapus: </span>
                      <span className="font-mono">{simulationResult.trace.noPunctuation || '-'}</span>
                    </div>
                    <div>
                      <span style={{ color: theme.textMuted }}>Kata anti-leakage dihapus: </span>
                      <span className="font-mono">
                        {simulationResult.trace.removedLeakage.join(', ') || '(tidak ada)'}
                      </span>
                    </div>
                    <div>
                      <span style={{ color: theme.textMuted }}>Hasil akhir: </span>
                      <span className="font-mono">{simulationResult.trace.ulasanClean || '(kosong)'}</span>
                    </div>
                  </div>
                )}
              </section>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

function IslamicOctagramMark({ accent, gold }: { accent: string; gold: string }) {
  return (
    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true" className="shrink-0">
      <rect
        x="4.5"
        y="4.5"
        width="15"
        height="15"
        rx="2"
        stroke={accent}
        strokeWidth="1.5"
      />
      <rect
        x="4.5"
        y="4.5"
        width="15"
        height="15"
        rx="2"
        transform="rotate(45 12 12)"
        stroke={gold}
        strokeWidth="1.2"
        strokeOpacity="0.8"
      />
      <circle cx="12" cy="12" r="2.2" fill={accent} />
    </svg>
  );
}

function MetricBox({
  label,
  value,
  note,
  theme,
  accentValue = false,
}: {
  label: string;
  value: string;
  note: string;
  theme: ThemeTokens;
  accentValue?: boolean;
}) {
  return (
    <div className={`p-5 ${theme.surfaceClass}`} style={theme.surfaceStyle}>
      <div className="text-xs" style={{ color: theme.textMuted }}>
        {label}
      </div>
      <div
        className="text-2xl font-bold mt-1.5 tabular-nums"
        style={{ color: accentValue ? theme.accentHex : theme.textPrimary }}
      >
        {value}
      </div>
      <div className="text-xs mt-1" style={{ color: theme.textMuted }}>
        {note}
      </div>
    </div>
  );
}

function DonutChart({
  counts,
  total,
  theme,
}: {
  counts: Record<SentimentClass, number>;
  total: number;
  theme: ThemeTokens;
}) {
  const radius = 62;
  const circumference = 2 * Math.PI * radius;
  let offset = 0;

  return (
    <svg width="168" height="168" viewBox="0 0 168 168" className="shrink-0">
      <g transform="rotate(-90 84 84)">
        {SENTIMENT_LABELS.map((lbl) => {
          const val = counts[lbl];
          const fraction = total > 0 ? val / total : 0;
          const dash = fraction * circumference;
          const currentOffset = offset;
          offset += dash;
          return (
            <circle
              key={lbl}
              cx="84"
              cy="84"
              r={radius}
              fill="transparent"
              stroke={SENTIMENT_CHART_COLOR[lbl]}
              strokeWidth="22"
              strokeDasharray={`${dash} ${circumference - dash}`}
              strokeDashoffset={-currentOffset}
            />
          );
        })}
      </g>
      <text
        x="84"
        y="80"
        textAnchor="middle"
        fill={theme.textPrimary}
        className="text-lg font-bold font-mono"
      >
        {total}
      </text>
      <text x="84" y="98" textAnchor="middle" fill={theme.textMuted} className="text-[11px]">
        Ulasan
      </text>
    </svg>
  );
}

function LineChartCard({
  title,
  epochs,
  seriesA,
  seriesB,
  labelA,
  labelB,
  colorA,
  colorB,
  minY,
  maxY,
  bestEpoch,
  theme,
}: {
  title: string;
  epochs: number[];
  seriesA: number[];
  seriesB: number[];
  labelA: string;
  labelB: string;
  colorA: string;
  colorB: string;
  minY: number;
  maxY: number;
  bestEpoch: number;
  theme: ThemeTokens;
}) {
  const width = 480;
  const height = 210;
  const padL = 42;
  const padR = 16;
  const padT = 18;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const toX = (idx: number) =>
    epochs.length > 1 ? padL + (idx / (epochs.length - 1)) * plotW : padL + plotW / 2;
  const toY = (v: number) =>
    padT + (1 - (Math.min(Math.max(v, minY), maxY) - minY) / (maxY - minY)) * plotH;

  const pathFor = (arr: number[]) =>
    arr.map((v, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(v).toFixed(1)}`).join(' ');

  const bestIdx = epochs.indexOf(bestEpoch);
  const yTicks = [minY, (minY + maxY) / 2, maxY];

  return (
    <div className="p-4 border rounded-xl" style={theme.subSurfaceStyle}>
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div className="text-xs font-semibold">{title}</div>
        <div className="flex items-center gap-3 text-[11px]" style={{ color: theme.textMuted }}>
          <span className="flex items-center gap-1">
            <span className="w-3 h-0.5 inline-block" style={{ backgroundColor: colorA }} />
            {labelA}
          </span>
          <span className="flex items-center gap-1">
            <span className="w-3 h-0.5 inline-block" style={{ backgroundColor: colorB }} />
            {labelB}
          </span>
        </div>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto">
        {yTicks.map((tick) => {
          const y = toY(tick);
          return (
            <g key={tick}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke={theme.borderColor} strokeWidth="1" />
              <text
                x={padL - 6}
                y={y + 3}
                textAnchor="end"
                fill={theme.textMuted}
                className="text-[10px] font-mono"
              >
                {tick.toFixed(2)}
              </text>
            </g>
          );
        })}

        {bestIdx >= 0 && (
          <line
            x1={toX(bestIdx)}
            y1={padT}
            x2={toX(bestIdx)}
            y2={height - padB}
            stroke={theme.textMuted}
            strokeOpacity="0.45"
            strokeWidth="1"
            strokeDasharray="4 3"
          />
        )}

        <path d={pathFor(seriesA)} fill="none" stroke={colorA} strokeWidth="2.2" />
        <path d={pathFor(seriesB)} fill="none" stroke={colorB} strokeWidth="2.2" strokeDasharray="5 3" />

        {epochs.map((ep, i) => (
          <g key={ep}>
            <circle cx={toX(i)} cy={toY(seriesA[i])} r="3" fill={colorA} />
            <circle cx={toX(i)} cy={toY(seriesB[i])} r="3" fill={colorB} />
            <text
              x={toX(i)}
              y={height - 8}
              textAnchor="middle"
              fill={theme.textMuted}
              className="text-[10px] font-mono"
            >
              {ep}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}
