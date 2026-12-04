// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Réglages → « Modèles en ligne (API) » : Claude, GPT, Gemini… avec la clé d'API de l'utilisateur (agent/api-en-ligne.ts).
 * La clé est envoyée une fois au serveur de Lumen, qui l'essaie puis la garde (~/.lumen/api-en-ligne, droits 600) ; elle
 * n'est jamais réaffichée (seulement « …abcd »). Ces modèles apparaissent ensuite dans le sélecteur, groupe « En ligne ».
 */
import { useEffect, useState } from 'react'
import { Globe, KeyRound, Plus, Trash } from 'lucide-react'
import { toast, useStore } from '../store'
import { Button, Tag, useArmed } from './ui'

type Connu = { id: string; nom: string; url: string; aide: string }
type Configure = { id: string; genre: 'anthropic' | 'openai'; nom: string; url: string; cle: string; actif: boolean; modeles: number; erreur: string | null }
type Vue = { connus: Connu[]; fournisseurs: Configure[] }

async function appel<T>(chemin: string, corps?: unknown): Promise<T> {
  const r = await fetch(`/api-en-ligne${chemin}`, {
    method: corps === undefined ? 'GET' : 'POST',
    headers: { 'x-lumen-api': '1', ...(corps === undefined ? {} : { 'Content-Type': 'application/json' }) },
    body: corps === undefined ? undefined : JSON.stringify(corps),
  })
  const json = (await r.json().catch(() => ({}))) as T & { error?: string }
  if (!r.ok) throw new Error(json.error ?? `Erreur ${r.status}`)
  return json
}

/** Bouton « Retirer » à deux clics (le second confirme). */
function Retirer({ onRetirer }: { onRetirer: () => void }) {
  const [arme, armer] = useArmed()
  return (
    <Button small variant={arme ? 'danger' : 'ghost'} icon={Trash} onClick={() => armer() && onRetirer()}>
      {arme ? 'Confirmer' : 'Retirer'}
    </Button>
  )
}

export function ApiEnLigneSection() {
  const [vue, setVue] = useState<Vue | null>(null)
  const [indispo, setIndispo] = useState(false)
  const [ouvert, setOuvert] = useState<string | null>(null)
  const [cle, setCle] = useState('')
  const [autre, setAutre] = useState({ id: '', nom: '', url: '' })
  const [occupe, setOccupe] = useState(false)

  useEffect(() => {
    appel<Vue>('/reglages').then(setVue, () => setIndispo(true))
  }, [])

  const appliquer = async (chemin: string, corps: Record<string, unknown>, succes?: (v: Vue) => string) => {
    setOccupe(true)
    try {
      const v = await appel<Vue>(chemin, corps)
      setVue(v)
      if (succes) toast(succes(v), 'success')
      void useStore.getState().refreshRuntime(true) // la liste des modèles du sélecteur
      return true
    } catch (e) {
      toast((e as Error).message, 'danger')
      return false
    } finally {
      setOccupe(false)
    }
  }

  const enregistrer = async (id: string, extra: Record<string, unknown> = {}) => {
    const ok = await appliquer('/reglages', { id, cle: cle.trim(), ...extra }, (v) => {
      const f = v.fournisseurs.find((x) => x.id === id)
      return `${f?.nom ?? id} : clé acceptée, ${f?.modeles ?? 0} modèle${(f?.modeles ?? 0) > 1 ? 's' : ''} dans le sélecteur.`
    })
    if (ok) {
      setCle('')
      setOuvert(null)
      setAutre({ id: '', nom: '', url: '' })
    }
  }

  if (indispo) return null
  const configures = new Map((vue?.fournisseurs ?? []).map((f) => [f.id, f]))
  // Les fournisseurs connus d'abord (configurés ou non), puis les « autres » ajoutés à la main
  const lignes: { id: string; nom: string; aide?: string; f?: Configure }[] = [
    ...(vue?.connus ?? []).map((c) => ({ id: c.id, nom: c.nom, aide: c.aide, f: configures.get(c.id) })),
    ...(vue?.fournisseurs ?? []).filter((f) => !vue?.connus.some((c) => c.id === f.id)).map((f) => ({ id: f.id, nom: f.nom, aide: f.url, f })),
  ]

  const formulaireCle = (id: string, aide?: string) => (
    <div className="field-row" style={{ flexWrap: 'wrap' }}>
      <input
        className="input mono"
        type="password"
        autoComplete="off"
        spellCheck={false}
        value={cle}
        onChange={(e) => setCle(e.target.value)}
        onKeyDown={(e) => e.key === 'Enter' && cle.trim() && void enregistrer(id)}
        placeholder="Clé d’API"
        aria-label="Clé d’API"
        style={{ flex: 1, minWidth: 220 }}
      />
      <Button small variant="primary" disabled={occupe || !cle.trim()} onClick={() => void enregistrer(id)}>
        {occupe ? 'Essai…' : 'Enregistrer'}
      </Button>
      <Button small variant="ghost" onClick={() => (setOuvert(null), setCle(''))}>
        Annuler
      </Button>
      {aide ? <span className="caption muted" style={{ width: '100%' }}>Où la trouver : {aide}</span> : null}
    </div>
  )

  return (
    <section className="dialog-section">
      <span className="label">
        <Globe size={14} style={{ verticalAlign: '-2px' }} /> Modèles en ligne (API)
      </span>
      <p className="caption muted">
        Claude, GPT, Gemini, Mistral… avec votre propre clé d’API, à côté de vos modèles locaux (groupe « En ligne » du sélecteur).{' '}
        <b>Avec ces modèles, rien n’est plus local</b> : vos messages, images et résultats d’outils partent chez le fournisseur, qui les
        traite selon ses conditions et les facture à son tarif. Les actions (mode Agent, fichiers, labos) restent sur cet ordinateur et
        demandent toujours votre accord. La clé reste sur cet ordinateur et n’est jamais réaffichée.
      </p>

      {lignes.map(({ id, nom, aide, f }) => (
        <div key={id}>
          <div className="field-row">
            <span className="toggle-text">
              <span className="label-sm">
                {nom}{' '}
                {f ? (
                  f.actif ? (
                    f.erreur ? (
                      <Tag tone="danger">erreur</Tag>
                    ) : (
                      <Tag tone="success">{`${f.modeles} modèle${f.modeles > 1 ? 's' : ''}`}</Tag>
                    )
                  ) : (
                    <Tag>désactivé</Tag>
                  )
                ) : null}
              </span>
              <span className="caption muted">{f ? `Clé ${f.cle}${f.erreur ? ` · ${f.erreur}` : ''}` : 'Pas de clé'}</span>
            </span>
            {f && (
              <Button small variant="ghost" disabled={occupe} onClick={() => void appliquer('/reglages', { id, actif: !f.actif })}>
                {f.actif ? 'Désactiver' : 'Activer'}
              </Button>
            )}
            <Button small icon={KeyRound} disabled={occupe} onClick={() => (setOuvert(ouvert === id ? null : id), setCle(''))}>
              {f ? 'Changer la clé' : 'Ajouter une clé'}
            </Button>
            {f && <Retirer onRetirer={() => void appliquer('/retirer', { id }, () => `${nom} : clé oubliée.`)} />}
          </div>
          {ouvert === id && formulaireCle(id, aide)}
        </div>
      ))}

      <div className="field-row">
        <span className="toggle-text">
          <span className="label-sm">Autre fournisseur, au format d’OpenAI</span>
          <span className="caption muted">Toute API « chat completions » : son adresse (https://…/v1), un identifiant court et la clé.</span>
        </span>
        <Button small icon={Plus} disabled={occupe} onClick={() => (setOuvert(ouvert === '+autre' ? null : '+autre'), setCle(''))}>
          Ajouter
        </Button>
      </div>
      {ouvert === '+autre' && (
        <div className="field-row" style={{ flexWrap: 'wrap' }}>
          <input className="input" value={autre.nom} onChange={(e) => setAutre({ ...autre, nom: e.target.value })} placeholder="Nom (ex. Mon serveur)" style={{ flex: 1, minWidth: 160 }} />
          <input
            className="input mono"
            value={autre.id}
            onChange={(e) => setAutre({ ...autre, id: e.target.value.toLowerCase().replace(/[^a-z0-9-]/g, '') })}
            placeholder="identifiant (ex. monserveur)"
            spellCheck={false}
            style={{ width: 200 }}
          />
          <input className="input mono" value={autre.url} onChange={(e) => setAutre({ ...autre, url: e.target.value })} placeholder="https://…/v1" spellCheck={false} style={{ flex: 2, minWidth: 220 }} />
          <input className="input mono" type="password" autoComplete="off" value={cle} onChange={(e) => setCle(e.target.value)} placeholder="Clé d’API" style={{ flex: 1, minWidth: 200 }} />
          <Button small variant="primary" disabled={occupe || !autre.id || !autre.url.trim() || !cle.trim()} onClick={() => void enregistrer(autre.id, { nom: autre.nom.trim() || autre.id, url: autre.url.trim(), genre: 'openai' })}>
            {occupe ? 'Essai…' : 'Enregistrer'}
          </Button>
        </div>
      )}
    </section>
  )
}
