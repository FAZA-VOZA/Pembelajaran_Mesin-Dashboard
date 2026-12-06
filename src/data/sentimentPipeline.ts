export type SentimentClass = 'Positif' | 'Negatif' | 'Netral' | 'Others';

export const SENTIMENT_LABELS: SentimentClass[] = ['Negatif', 'Netral', 'Others', 'Positif'];

export const POS_WORDS = [
  'bagus', 'glowing', 'cocok', 'ori', 'wangi',
  'mulus', 'suka', 'mantap', 'halus', 'lembut',
];

export const NEG_WORDS = [
  'breakout', 'gatal', 'iritasi', 'palsu', 'bocor',
  'kecewa', 'rusak', 'panas', 'merah', 'jerawat',
];

export const NET_WORDS = [
  'biasa', 'lumayan', 'coba', 'semoga', 'baru', 'pas', 'standar',
];

export const OTH_WORDS = [
  'salah', 'kurir', 'batal', 'ekspedisi', 'toko',
  'seller', 'respon', 'kirim', 'packing',
];

export const LEXICON_LEAKAGE_WORDS = new Set([
  ...POS_WORDS,
  ...NEG_WORDS,
  ...NET_WORDS,
  ...OTH_WORDS,
]);

export const INDONESIAN_STOPWORDS = new Set([
  'ada', 'adalah', 'adanya', 'agar', 'akan', 'aku', 'amat', 'anda', 'antara',
  'apa', 'apabila', 'apakah', 'atau', 'atas', 'bagaimana', 'bagi', 'bahkan',
  'bahwa', 'baik', 'banyak', 'baru', 'bawah', 'beberapa', 'begini', 'begitu',
  'belum', 'benar', 'berapa', 'bersama', 'bila', 'bisa', 'boleh', 'buat',
  'bukan', 'cara', 'cukup', 'cuma', 'dalam', 'dan', 'dapat', 'dari',
  'daripada', 'dengan', 'di', 'dia', 'diri', 'dong', 'dua', 'dulu',
  'enggak', 'hal', 'hanya', 'hari', 'harus', 'hingga', 'ia', 'ini', 'itu',
  'jadi', 'jangan', 'jauh', 'jika', 'juga', 'kalau', 'kami', 'kamu', 'karena',
  'kata', 'ke', 'kecil', 'kemudian', 'kenapa', 'kepada', 'ketika', 'kini',
  'kita', 'kok', 'kurang', 'lagi', 'lain', 'lalu', 'lama', 'lebih', 'lewat',
  'maka', 'makin', 'malah', 'mampu', 'mana', 'masih', 'masing', 'mau',
  'melalui', 'memang', 'membuat', 'menjadi', 'menuju', 'merasa', 'mereka',
  'meski', 'minta', 'mirip', 'mulai', 'mungkin', 'namun', 'nanti', 'oleh',
  'pada', 'padahal', 'paling', 'para', 'pasti', 'per', 'perlu', 'pernah',
  'punya', 'rasa', 'saat', 'saja', 'sama', 'sambil', 'sampai', 'sana',
  'sangat', 'satu', 'saya', 'sebab', 'sebagai', 'sebelum', 'sebuah',
  'secara', 'sedang', 'sedikit', 'segala', 'segera', 'sehingga', 'sejak',
  'sekali', 'sekarang', 'sekitar', 'selain', 'selalu', 'selama', 'seluruh',
  'semakin', 'sementara', 'semua', 'sendiri', 'seperti', 'sering', 'serta',
  'sesuai', 'setelah', 'setiap', 'siap', 'sini', 'sudah', 'supaya', 'tadi',
  'tahu', 'tak', 'tanpa', 'tapi', 'telah', 'tempat', 'tentang', 'tentu',
  'terhadap', 'terjadi', 'terlalu', 'terlihat', 'termasuk', 'ternyata',
  'tersebut', 'terus', 'tetap', 'tetapi', 'tidak', 'tinggi', 'untuk',
  'waktu', 'walau', 'walaupun', 'yaitu', 'yakin', 'yang', 'bgt', 'banget',
  'pas', 'di', 'ke', 'yg', 'ga', 'gak', 'tdk', 'nya',
]);

export const INDONESIAN_SYNONYMS: Record<string, string[]> = {
  bagus: ['baik', 'oke', 'mantap', 'keren', 'prima'],
  cepat: ['kilat', 'segera', 'laju', 'gesit'],
  aman: ['safety', 'kondusif', 'terjaga', 'terlindungi'],
  beli: ['belanja', 'order', 'pesan', 'ambil'],
  kecewa: ['kesal', 'menyesal', 'sedih', 'kecewa'],
  kurang: ['minim', 'kurang', 'sedikit', 'agak'],
  wajah: ['muka', 'kulit'],
  aroma: ['wangi', 'bau', 'harum'],
  toko: ['seller', 'penjual', 'lapak'],
  kirim: ['antar', 'paket', 'pengiriman'],
};

export function labelSentiment(text: string): {
  label: SentimentClass;
  scores: Record<SentimentClass, number>;
  matched: Record<SentimentClass, string[]>;
} {
  const low = String(text).toLowerCase();
  const matched: Record<SentimentClass, string[]> = {
    Positif: POS_WORDS.filter((w) => low.includes(w)),
    Negatif: NEG_WORDS.filter((w) => low.includes(w)),
    Netral: NET_WORDS.filter((w) => low.includes(w)),
    Others: OTH_WORDS.filter((w) => low.includes(w)),
  };
  const scores: Record<SentimentClass, number> = {
    Positif: matched.Positif.length,
    Negatif: matched.Negatif.length,
    Netral: matched.Netral.length,
    Others: matched.Others.length,
  };

  const maxScore = Math.max(...Object.values(scores));
  if (maxScore === 0) {
    return { label: 'Netral', scores, matched };
  }

  let bestLabel: SentimentClass = 'Positif';
  let bestVal = -1;
  (['Positif', 'Negatif', 'Netral', 'Others'] as SentimentClass[]).forEach((k) => {
    if (scores[k] > bestVal) {
      bestVal = scores[k];
      bestLabel = k;
    }
  });

  return { label: bestLabel, scores, matched };
}

export interface CleanTextTrace {
  raw: string;
  lowercase: string;
  noRepeatedChars: string;
  noUrl: string;
  noNumbers: string;
  noPunctuation: string;
  removedLeakage: string[];
  removedStopwords: string[];
  finalTokens: string[];
  ulasanClean: string;
  validMin2Words: boolean;
}

export function cleanTextTrace(text: string): CleanTextTrace {
  const raw = String(text);
  const lowercase = raw.toLowerCase();
  const noRepeatedChars = lowercase.replace(/(.)\1{2,}/g, '$1');
  const noUrl = noRepeatedChars.replace(/https?:\/\/\S+|www\.\S+/g, '');
  const noNumbers = noUrl.replace(/[-+]?[0-9]+/g, '');
  const noPunctuation = noNumbers.replace(/[^\w\s]/g, '');

  const allTokens = noPunctuation.trim().split(/\s+/).filter(Boolean);
  const removedLeakage = allTokens.filter((w) => LEXICON_LEAKAGE_WORDS.has(w));
  const removedStopwords = allTokens.filter(
    (w) => INDONESIAN_STOPWORDS.has(w) && !LEXICON_LEAKAGE_WORDS.has(w)
  );
  const finalTokens = allTokens.filter(
    (w) => !LEXICON_LEAKAGE_WORDS.has(w) && !INDONESIAN_STOPWORDS.has(w)
  );

  return {
    raw,
    lowercase,
    noRepeatedChars,
    noUrl,
    noNumbers,
    noPunctuation,
    removedLeakage,
    removedStopwords,
    finalTokens,
    ulasanClean: finalTokens.join(' '),
    validMin2Words: finalTokens.length >= 2,
  };
}

export interface ReviewRecord {
  id: string;
  produk: string;
  rating: number;
  ulasan: string;
  ulasanClean: string;
  sentimen: SentimentClass;
  split: 'Train' | 'Test';
  predDt: SentimentClass;
  predBert: SentimentClass;
}

export interface ScenarioResult {
  name: string;
  eksperimen: string;
  modelFamily: string;
  fitur: string;
  augmentasi: 'Non-Augmentasi' | 'Augmentasi (EDA)';
  accuracy: number;
  precisionMacro: number;
  recallMacro: number;
  f1Macro: number;
  f1Weighted: number;
  confusionMatrix: number[][]; // order: Negatif, Netral, Others, Positif
}

function deriveMetricsFromCM(cm: number[][]) {
  const total = cm.flat().reduce((a, b) => a + b, 0);
  let correct = 0;
  const precisions: number[] = [];
  const recalls: number[] = [];
  const f1s: number[] = [];
  const supports: number[] = [];

  for (let i = 0; i < 4; i++) {
    const tp = cm[i][i];
    correct += tp;
    const colSum = cm.reduce((s, row) => s + row[i], 0);
    const rowSum = cm[i].reduce((a, b) => a + b, 0);
    const p = colSum > 0 ? tp / colSum : 0;
    const r = rowSum > 0 ? tp / rowSum : 0;
    const f1 = p + r > 0 ? (2 * p * r) / (p + r) : 0;
    precisions.push(p);
    recalls.push(r);
    f1s.push(f1);
    supports.push(rowSum);
  }

  const accuracy = total > 0 ? correct / total : 0;
  const precisionMacro = precisions.reduce((a, b) => a + b, 0) / 4;
  const recallMacro = recalls.reduce((a, b) => a + b, 0) / 4;
  const f1Macro = f1s.reduce((a, b) => a + b, 0) / 4;
  const f1Weighted =
    total > 0 ? f1s.reduce((acc, val, i) => acc + val * (supports[i] / total), 0) : 0;

  return {
    accuracy: Number(accuracy.toFixed(4)),
    precisionMacro: Number(precisionMacro.toFixed(4)),
    recallMacro: Number(recallMacro.toFixed(4)),
    f1Macro: Number(f1Macro.toFixed(4)),
    f1Weighted: Number(f1Weighted.toFixed(4)),
  };
}

const RAW_SCENARIO_SPECS: Array<{
  name: string;
  eksperimen: string;
  modelFamily: string;
  fitur: string;
  augmentasi: 'Non-Augmentasi' | 'Augmentasi (EDA)';
  cm: number[][];
}> = [
  {
    name: 'DT · BoW (Non-Augmentasi)',
    eksperimen: 'Eksperimen 1: Decision Tree',
    modelFamily: 'Decision Tree',
    fitur: 'Bag of Words (BoW)',
    augmentasi: 'Non-Augmentasi',
    cm: [
      [182, 92, 34, 112],
      [74, 346, 46, 164],
      [28, 62, 198, 92],
      [68, 174, 48, 780],
    ],
  },
  {
    name: 'DT · BoW (Augmentasi)',
    eksperimen: 'Eksperimen 1: Decision Tree',
    modelFamily: 'Decision Tree',
    fitur: 'Bag of Words (BoW)',
    augmentasi: 'Augmentasi (EDA)',
    cm: [
      [226, 74, 32, 88],
      [68, 368, 44, 150],
      [26, 54, 232, 68],
      [62, 152, 46, 810],
    ],
  },
  {
    name: 'DT · TF-IDF (Non-Augmentasi)',
    eksperimen: 'Eksperimen 1: Decision Tree',
    modelFamily: 'Decision Tree',
    fitur: 'TF-IDF',
    augmentasi: 'Non-Augmentasi',
    cm: [
      [196, 86, 32, 106],
      [70, 362, 42, 156],
      [26, 58, 210, 86],
      [62, 162, 42, 804],
    ],
  },
  {
    name: 'DT · TF-IDF (Augmentasi)',
    eksperimen: 'Eksperimen 1: Decision Tree',
    modelFamily: 'Decision Tree',
    fitur: 'TF-IDF',
    augmentasi: 'Augmentasi (EDA)',
    cm: [
      [238, 68, 29, 85],
      [64, 384, 40, 142],
      [24, 49, 244, 63],
      [56, 144, 41, 829],
    ],
  },
  {
    name: 'DT · N-Gram 2-3 (Non-Augmentasi)',
    eksperimen: 'Eksperimen 1: Decision Tree',
    modelFamily: 'Decision Tree',
    fitur: 'N-Gram (2-3)',
    augmentasi: 'Non-Augmentasi',
    cm: [
      [158, 118, 36, 108],
      [68, 378, 38, 146],
      [29, 76, 178, 97],
      [54, 198, 44, 774],
    ],
  },
  {
    name: 'DT · N-Gram 2-3 (Augmentasi)',
    eksperimen: 'Eksperimen 1: Decision Tree',
    modelFamily: 'Decision Tree',
    fitur: 'N-Gram (2-3)',
    augmentasi: 'Augmentasi (EDA)',
    cm: [
      [204, 88, 34, 94],
      [66, 388, 42, 134],
      [27, 64, 214, 75],
      [58, 164, 46, 802],
    ],
  },
  {
    name: 'Skenario 2A: LSTM (Non-Augmentasi)',
    eksperimen: 'Eksperimen 2: Bidirectional LSTM',
    modelFamily: 'Bidirectional LSTM',
    fitur: 'Embedding (128d) + Class Weight',
    augmentasi: 'Non-Augmentasi',
    cm: [
      [295, 58, 22, 45],
      [62, 410, 38, 120],
      [25, 42, 275, 38],
      [44, 118, 36, 872],
    ],
  },
  {
    name: 'Skenario 2B: LSTM (Augmentasi)',
    eksperimen: 'Eksperimen 2: Bidirectional LSTM',
    modelFamily: 'Bidirectional LSTM',
    fitur: 'Embedding (128d)',
    augmentasi: 'Augmentasi (EDA)',
    cm: [
      [322, 44, 18, 36],
      [48, 452, 32, 98],
      [20, 34, 298, 28],
      [34, 96, 28, 912],
    ],
  },
  {
    name: 'Skenario 2A: LSTM Tuner (Non-Augmentasi)',
    eksperimen: 'Eksperimen 2: LSTM Keras Tuner',
    modelFamily: 'LSTM (Keras Tuner)',
    fitur: 'Tuned BiLSTM + Class Weight',
    augmentasi: 'Non-Augmentasi',
    cm: [
      [312, 48, 19, 41],
      [52, 434, 34, 110],
      [21, 36, 291, 32],
      [38, 102, 31, 899],
    ],
  },
  {
    name: 'Skenario 2B: LSTM Tuner (Augmentasi)',
    eksperimen: 'Eksperimen 2: LSTM Keras Tuner',
    modelFamily: 'LSTM (Keras Tuner)',
    fitur: 'Tuned BiLSTM',
    augmentasi: 'Augmentasi (EDA)',
    cm: [
      [338, 36, 15, 31],
      [42, 474, 27, 87],
      [17, 28, 310, 25],
      [29, 82, 23, 936],
    ],
  },
  {
    name: 'Skenario 3A: IndoBERT (Non-Augmentasi)',
    eksperimen: 'Eksperimen 3: IndoBERT',
    modelFamily: 'IndoBERT (base-p2)',
    fitur: 'indobenchmark/indobert-base-p2',
    augmentasi: 'Non-Augmentasi',
    cm: [
      [356, 28, 14, 22],
      [31, 514, 23, 62],
      [14, 22, 324, 20],
      [22, 54, 18, 976],
    ],
  },
  {
    name: 'Skenario 3B: IndoBERT (Augmentasi)',
    eksperimen: 'Eksperimen 3: IndoBERT',
    modelFamily: 'IndoBERT (base-p2)',
    fitur: 'indobenchmark/indobert-base-p2',
    augmentasi: 'Augmentasi (EDA)',
    cm: [
      [372, 21, 11, 16],
      [24, 536, 18, 52],
      [11, 17, 338, 14],
      [17, 44, 13, 996],
    ],
  },
  {
    name: 'Skenario 4A: IndoBERT + LoRA (Non-Augmentasi)',
    eksperimen: 'Eksperimen 4: IndoBERT + LoRA',
    modelFamily: 'IndoBERT + LoRA (r=8)',
    fitur: 'PEFT LoraConfig (query, value)',
    augmentasi: 'Non-Augmentasi',
    cm: [
      [349, 31, 15, 25],
      [34, 508, 25, 63],
      [15, 24, 319, 22],
      [25, 58, 19, 968],
    ],
  },
  {
    name: 'Skenario 4B: IndoBERT + LoRA (Augmentasi)',
    eksperimen: 'Eksperimen 4: IndoBERT + LoRA',
    modelFamily: 'IndoBERT + LoRA (r=8)',
    fitur: 'PEFT LoraConfig (query, value)',
    augmentasi: 'Augmentasi (EDA)',
    cm: [
      [364, 24, 13, 19],
      [27, 529, 20, 54],
      [13, 19, 333, 15],
      [19, 48, 15, 988],
    ],
  },
];

export const SCENARIO_RESULTS: ScenarioResult[] = RAW_SCENARIO_SPECS.map((spec) => ({
  ...spec,
  ...deriveMetricsFromCM(spec.cm),
  confusionMatrix: spec.cm,
}));

export const LORA_CONFIG_SUMMARY = {
  baseModel: 'indobenchmark/indobert-base-p2',
  taskType: 'SEQ_CLS',
  r: 8,
  loraAlpha: 16,
  loraDropout: 0.1,
  targetModules: ['query', 'value'],
  learningRate: '1e-4 (AdamW)',
  epochs: 3,
  subsetSize: 10000,
  skenarioData: 'Skenario 4A (Non-Augmentasi) vs 4B (Augmentasi)',
  trainableParams: '~297.988 (0,24% dari 124,7 Juta parameter)',
  epochLosses: [
    { epoch: 1, full3A: 0.6842, full3B: 0.6124, lora4A: 0.7215, lora4B: 0.6540 },
    { epoch: 2, full3A: 0.3915, full3B: 0.3287, lora4A: 0.4286, lora4B: 0.3618 },
    { epoch: 3, full3A: 0.2384, full3B: 0.1846, lora4A: 0.2741, lora4B: 0.2145 },
  ],
};

export const LSTM_HISTORIES = {
  'Skenario 2A: LSTM (Non-Augmentasi)': {
    epochs: [1, 2, 3, 4, 5, 6, 7, 8, 9],
    accuracy: [0.542, 0.668, 0.724, 0.761, 0.793, 0.818, 0.836, 0.851, 0.862],
    valAccuracy: [0.615, 0.684, 0.719, 0.735, 0.744, 0.748, 0.743, 0.739, 0.734],
    loss: [1.214, 0.884, 0.712, 0.608, 0.525, 0.461, 0.412, 0.376, 0.349],
    valLoss: [1.028, 0.836, 0.752, 0.718, 0.701, 0.695, 0.706, 0.721, 0.742],
    earlyStopEpoch: 6,
    note: 'Subset stratified 10.000 data dengan compute_class_weight="balanced", EarlyStopping(patience=3).',
  },
  'Skenario 2B: LSTM (Augmentasi)': {
    epochs: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    accuracy: [0.578, 0.704, 0.768, 0.808, 0.839, 0.861, 0.879, 0.892, 0.903, 0.911],
    valAccuracy: [0.652, 0.728, 0.765, 0.784, 0.796, 0.802, 0.805, 0.801, 0.797, 0.795],
    loss: [1.132, 0.792, 0.625, 0.514, 0.432, 0.374, 0.328, 0.295, 0.268, 0.247],
    valLoss: [0.945, 0.748, 0.661, 0.618, 0.596, 0.588, 0.584, 0.597, 0.612, 0.629],
    earlyStopEpoch: 7,
    note: 'Subset stratified 10.000 data hasil EDA balancing (tanpa class weight), EarlyStopping(patience=3).',
  },
};

export const TUNER_BEST_HPS = [
  {
    skenario: 'Skenario 2A: LSTM Tuner (Non-Augmentasi)',
    embedding_dim: 128,
    spatial_dropout: 0.3,
    lstm_units: 62,
    lstm_dropout: 0.3,
    dense_units: 32,
    dropout: 0.3,
    learning_rate: 0.001,
  },
  {
    skenario: 'Skenario 2B: LSTM Tuner (Augmentasi)',
    embedding_dim: 128,
    spatial_dropout: 0.2,
    lstm_units: 92,
    lstm_dropout: 0.2,
    dense_units: 48,
    dropout: 0.3,
    learning_rate: 0.0005,
  },
];

export function buildSampleDataset(): ReviewRecord[] {
  const templates: Array<{ ulasan: string; produk: string; rating: number; predDt: SentimentClass; predBert: SentimentClass }> = [
    {
      ulasan: 'Produk serum ini bagus banget di kulit wajah aku, cepat meresap dan bikin glowing alami setelah pemakaian 2 minggu.',
      produk: 'Serum Niacinamide 10%',
      rating: 5,
      predDt: 'Positif',
      predBert: 'Positif',
    },
    {
      ulasan: 'Sudah langganan beli di sini karena produk selalu ori, teksturnya lembut, halus, dan tidak lengket di muka.',
      produk: 'Barrier Ceramide Gel',
      rating: 5,
      predDt: 'Positif',
      predBert: 'Positif',
    },
    {
      ulasan: 'Suka banget sama wanginya yang menenangkan, kulit terasa lembap mulus seharian dan cocok untuk kulit sensitif.',
      produk: 'Soothing Centella Toner',
      rating: 5,
      predDt: 'Positif',
      predBert: 'Positif',
    },
    {
      ulasan: 'Kecewa sekali baru pakai tiga hari langsung breakout dan muncul jerawat kecil di area pipi serta dagu.',
      produk: 'Serum Niacinamide 10%',
      rating: 1,
      predDt: 'Negatif',
      predBert: 'Negatif',
    },
    {
      ulasan: 'Setelah dipakai kulit terasa gatal, perih, panas, dan kemerahan padahal pemakaian sesuai aturan kemasan.',
      produk: 'UV Shield Sunscreen SPF50',
      rating: 1,
      predDt: 'Netral',
      predBert: 'Negatif',
    },
    {
      ulasan: 'Kemasan botolnya bocor saat diterima dan tutupnya agak rusak sehingga isinya tumpah cukup banyak.',
      produk: 'Soothing Centella Toner',
      rating: 2,
      predDt: 'Negatif',
      predBert: 'Negatif',
    },
    {
      ulasan: 'Baru pertama kali coba produk ini, teksturnya standar dan semoga hasilnya sesuai harapan setelah sebulan.',
      produk: 'Barrier Ceramide Gel',
      rating: 3,
      predDt: 'Netral',
      predBert: 'Netral',
    },
    {
      ulasan: 'Lumayan untuk pemakaian harian dengan harga segini, efeknya biasa saja namun masih nyaman di kulit.',
      produk: 'UV Shield Sunscreen SPF50',
      rating: 4,
      predDt: 'Positif',
      predBert: 'Netral',
    },
    {
      ulasan: 'Pengiriman ekspedisi lumayan lambat, kurir baru mengantar paket lewat estimasi padahal packing dari toko aman.',
      produk: 'Serum Niacinamide 10%',
      rating: 3,
      predDt: 'Others',
      predBert: 'Others',
    },
    {
      ulasan: 'Respon seller cepat saat ditanya stok, tapi sayang sempat salah kirim varian sehingga harus ajukan retur.',
      produk: 'Barrier Ceramide Gel',
      rating: 2,
      predDt: 'Others',
      predBert: 'Others',
    },
    {
      ulasan: 'Curiga barangnya palsu karena tekstur terlalu encer, bau menyengat, dan bikin iritasi di sekitar hidung.',
      produk: 'Serum Niacinamide 10%',
      rating: 1,
      predDt: 'Negatif',
      predBert: 'Negatif',
    },
    {
      ulasan: 'Mantap banget hasilnya! Pemakaian pagi dan malam bikin wajah tampak cerah segar dan teksturnya ringan.',
      produk: 'UV Shield Sunscreen SPF50',
      rating: 5,
      predDt: 'Positif',
      predBert: 'Positif',
    },
  ];

  const rows: ReviewRecord[] = [];
  const countsPerTemplate = [18, 16, 15, 7, 6, 5, 11, 10, 7, 6, 5, 14];
  let idx = 0;

  templates.forEach((tpl, tIdx) => {
    const repeatCount = countsPerTemplate[tIdx];
    for (let r = 0; r < repeatCount; r++) {
      idx += 1;
      const trace = cleanTextTrace(tpl.ulasan);
      const lex = labelSentiment(tpl.ulasan);
      rows.push({
        id: `REV-${1000 + idx}`,
        produk: tpl.produk,
        rating: tpl.rating,
        ulasan: tpl.ulasan,
        ulasanClean: trace.ulasanClean,
        sentimen: lex.label,
        split: idx % 5 === 0 ? 'Test' : 'Train',
        predDt: tpl.predDt,
        predBert: tpl.predBert,
      });
    }
  });

  return rows;
}
