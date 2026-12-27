// Mirror sklearn's char_wb 3–5 TF-IDF and multinomial logistic regression.
const dictionary = new Map(model.features.map((key, i) => [key, i]));

function classify(text) {
  const counts = new Map();
  for (const token of text.toLowerCase().trim().split(/\s+/u).filter(Boolean)) {
    const word = Array.from(' ' + token + ' ');
    for (let n = 3; n <= 5; n++) {
      for (let j = 0; j <= word.length - n; j++) {
        const id = dictionary.get(word.slice(j, j+n).join(''));
        if (id !== undefined) counts.set(id, (counts.get(id) || 0) + 1);
      }
      if (word.length <= n) break;
    }
  }
  const vector = Array.from(counts, ([i, count]) => [i, (1+Math.log(count))*model.idf[i]]);
  const norm = Math.hypot(...vector.map(pair => pair[1])) || 1;
  const logits = model.weights.map((row,k) =>
    vector.reduce((sum,[i,v]) => sum + v*row[i]/norm, model.intercept[k]));
  const exp = logits.map(x => Math.exp(x - Math.max(...logits)));
  const total = exp.reduce((a,b) => a+b);
  const ranked = model.labels.map((label,i) => ({label, score:exp[i]/total}))
    .sort((a,b) => b.score-a.score);
  return {ranked, matches:counts.size};
}

function route({ranked, matches}, threshold) {
  const [first, second] = ranked;
  const reasons = [];
  if (!matches) reasons.push('No familiar text fragments');
  if (first.score < threshold) reasons.push('Below the minimum score');
  if (first.score - second.score < model.gap) reasons.push('Top two scores too close');
  if (['refund','complaint'].includes(first.label)) reasons.push('Staff sign-off required');
  return reasons;
}
