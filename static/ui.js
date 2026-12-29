'use strict'
const $ = id => document.getElementById(id)
const offline = location.protocol === 'file:'
const sections = ['home', 'collection', 'results']
let catalog = {}
let objectURL = null
let ready = false
let pending = false
let current = 'home'

function node(tag, text, className) {
  const el = document.createElement(tag)
  if (text !== undefined) el.textContent = text
  if (className) el.className = className
  return el
}

function arrow() {
  return $('sphinx').lastElementChild.cloneNode(true)
}

function show(view) {
  if (pending && view !== 'results') return
  if (view !== 'results') {
    $('photo').removeAttribute('src')
    $('crop').removeAttribute('src')
    if (objectURL) URL.revokeObjectURL(objectURL)
    objectURL = null
  }
  current = view
  for (const section of sections) $(section).hidden = section !== view
  const active = view === 'collection' ? 'browse' : 'homeNav'
  for (const id of ['browse', 'homeNav']) {
    if (id === active) $(id).setAttribute('aria-current', 'page')
    else $(id).removeAttribute('aria-current')
  }
  $('error').hidden = true
  const target = {home:'choose', collection:'collectionHeading', results:'best'}[view]
  $(target).focus({preventScroll:true})
  window.scrollTo(0, 0)
}

function percent(value) {
  if (value > 0 && value < .001) return '<0.1%'
  if (value < 1 && value > .9995) return '>99.9%'
  return Number((value * 100).toFixed(1)) + '%'
}

function scoreRow(row, name, value, clickable = false) {
  const title = node('span', name)
  if (clickable) title.append(arrow())
  const meter = node('meter')
  meter.setAttribute('aria-label', name)
  meter.max = 1
  meter.value = value
  row.append(title, node('span', percent(value)), meter)
}

function describe(target, info) {
  const facts = node('div', undefined, 'facts')
  facts.append(node('span', info.period), node('span', info.context))
  const clue = node('p', undefined, 'clue')
  clue.append(node('b', 'Look for '), info.look_for.charAt(0).toLowerCase() + info.look_for.slice(1))
  target.replaceChildren(facts, node('p', info.description, 'description'), clue)
}

function entry(name, info = catalog[name]) {
  if (!info) return
  $('kind').textContent = info.category
  $('entryTitle').textContent = name
  describe($('details'), info)
  $('metrics').replaceChildren()
  for (const [key, label] of [['precision','Precision'], ['recall','Recall'], ['f1','F1 score']]) {
    const row = node('div', undefined, 'metric')
    scoreRow(row, label, info.test[key])
    $('metrics').append(row)
  }
  $('support').textContent = 'The notebook’s test set included ' + info.test.support +
    ' images of this subject. Scores are rounded and can vary widely for small samples.'
  $('source').hidden = !info.source
  if (info.source) $('source').href = info.source
  $('entry').showModal()
  $('entry').scrollTop = 0
}

function renderList() {
  const filter = $('category').value
  const query = $('query').value.trim().toLowerCase()
  const cards = []
  for (const [name, info] of Object.entries(catalog)) {
    if (filter && info.category !== filter) continue
    const terms = [name, info.context, info.category, info.period, info.description].join(' ')
    if (!terms.toLowerCase().includes(query)) continue
    const button = node('button')
    button.append(node('span', info.category, 'kicker'), node('strong', name), node('small', info.context), arrow())
    button.onclick = () => entry(name)
    cards.push(button)
  }
  $('count').textContent = cards.length ? cards.length + (cards.length === 1 ? ' subject' : ' subjects')
    : 'No matches. Try another name or category.'
  $('items').replaceChildren(...cards)
}

function setCatalog(data) {
  catalog = data
  const categories = new Set(Object.values(catalog).map(info => info.category))
  $('category').replaceChildren(new Option('All categories', ''))
  for (const name of [...categories].sort()) $('category').add(new Option(name, name))
  renderList()
}

async function check() {
  $('check').disabled = true
  $('setup').hidden = true
  try {
    if (offline) {
      await window.previewReady
      if (!window.previewData) throw Error('Start the Uvicorn server to open the full app.')
      setCatalog(window.previewData.collection)
      $('status').textContent = 'Offline preview'
      $('runtime').textContent = 'Offline preview supports browsing the collection. Start Uvicorn to identify photos.'
      return
    }
    const response = await fetch('/collection')
    if (!response.ok) throw Error('Could not load the collection.')
    setCatalog(await response.json())
    const health = await fetch('/health', {cache:'no-store'})
    const h = await health.json()
    if (!health.ok || !h.ready) throw Error(h.message || 'Model unavailable.')
    ready = true
    $('status').textContent = 'Model ready'
    $('runtime').textContent = 'Running locally on ' + h.device.toUpperCase() + ' · ' + h.backend
  } catch (error) {
    ready = false
    $('status').textContent = 'Model unavailable'
    $('runtime').textContent = $('reason').textContent = error instanceof TypeError
      ? 'Start the Uvicorn server and try again.' : error.message
    $('setup').hidden = false
  } finally {
    $('status').classList.toggle('ready', ready)
    $('check').disabled = false
  }
}

function toggleCrop(active) {
  $('crop').hidden = !active
  $('photo').hidden = active
  $('toggleCrop').setAttribute('aria-pressed', String(active))
  $('toggleCrop').textContent = active ? 'Show original' : 'Show model crop'
}

$('toggleCrop').onclick = () => toggleCrop($('crop').hidden)

function renderResult(result, src, label) {
  toggleCrop(false)
  $('toggleCrop').hidden = !result.crop_png
  if (result.crop_png) $('crop').src = 'data:image/png;base64,' + result.crop_png
  $('photo').src = src
  $('origin').textContent = label
  $('speed').textContent = offline ? 'Saved prediction' : result.inference_time_ms + ' ms'
  $('best').textContent = result.prediction
  describe($('summary'), result.top_k[0].info || catalog[result.prediction])
  $('matches').replaceChildren()
  for (const match of result.top_k) {
    const li = node('li')
    const button = node('button')
    scoreRow(button, match.label, match.score, true)
    button.onclick = () => entry(match.label, match.info)
    li.append(button)
    $('matches').append(li)
  }
  show('results')
}

function choose() {
  if (offline) $('offline').showModal()
  else if (!ready) check()
  else $('file').click()
}

async function identify(file) {
  if (pending || !file) return
  if (offline) return choose()
  if (!ready) return check()
  pending = true
  $('error').hidden = true
  const label = file.name
  try {
    $('busy').showModal()
    if (file.size > 10 * 1024 * 1024) throw Error('Choose an image up to 10 MB.')
    if (file.type && !['image/jpeg','image/png','image/webp'].includes(file.type))
      throw Error('Choose a JPG, PNG or WebP image.')
    const body = new FormData()
    body.append('file', file)
    const response = await fetch('/predict?include_crop=true', {method:'POST', body})
    if (response.status === 503) await check()
    const result = await response.json()
    if (!response.ok) throw Error(typeof result.detail === 'string' ? result.detail : 'Could not read this photo.')
    if (objectURL) URL.revokeObjectURL(objectURL)
    objectURL = URL.createObjectURL(file)
    $('busy').close()
    renderResult(result, objectURL, label)
  } catch (error) {
    pending = false
    if ($('busy').open) $('busy').close()
    show('home')
    $('error').textContent = error instanceof TypeError || error instanceof SyntaxError
      ? 'Could not analyze this image. Check the local server and try again.' : error.message
    $('error').hidden = false
    $('error').scrollIntoView({block:'nearest'})
    if (error instanceof TypeError) check()
  } finally {
    pending = false
  }
}

document.querySelectorAll('[data-home]').forEach(button => button.onclick = () => show('home'))
document.querySelectorAll('[data-open]').forEach(button => button.onclick = () => $(button.dataset.open).showModal())
document.querySelectorAll('dialog:not(#busy)').forEach(dialog => {
  dialog.querySelector('.close').onclick = () => dialog.close()
  dialog.onclick = e => {
    if (e.target !== dialog) return
    const r = dialog.getBoundingClientRect()
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close()
  }
})
$('busy').oncancel = e => e.preventDefault()
$('browse').onclick = () => show('collection')
$('query').oninput = $('category').onchange = renderList
$('sphinx').onclick = () => entry('Sphinx')
$('choose').onclick = choose
$('another').onclick = () => { show('home'); if (!offline) choose() }
$('check').onclick = check
$('file').onchange = e => { identify(e.target.files[0]); e.target.value = '' }
for (const type of ['dragover','dragleave','drop']) {
  window.addEventListener(type, e => {
    e.preventDefault()
    if (document.querySelector('dialog[open]') || current === 'collection') return
    $('zone').classList.toggle('drag', type === 'dragover')
    if (type === 'drop') identify(e.dataTransfer.files[0])
  })
}
check()
