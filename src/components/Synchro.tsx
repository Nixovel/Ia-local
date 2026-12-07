// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
/**
 * Synchronisation des conversations, projets, fichiers joints et souvenirs entre deux Lumen jumelés (agent/synchro.ts,
 * lib/synchro.ts) :
 *  - SynchroPcDistant : Réglages → « PC distant » (le Mac) : interrupteur, état (dernière synchro, en attente,
 *    transfert, erreurs, conflits), « Synchroniser maintenant », taille maximale des fichiers joints et débit loin ;
 *  - CaseSynchroJumelage : la case du jumelage qui demande la permission au PC ;
 *  - SynchroAppareil : Réglages → « Accès depuis le téléphone », sous chaque ordinateur jumelé (le PC) : permission
 *    « Synchroniser les conversations et fichiers » (coupée par défaut), son état, « Synchroniser maintenant » ;
 *  - IconeVenue : petite icône d'une conversation venue de l'autre ordinateur (barre latérale).
 */
import { useState } from 'react'
import { Laptop, RefreshCw } from 'lucide-react'
import { toast } from '../store'
import { reglerSynchro, relireSynchro, synchroniserMaintenant, useSynchro, useVenues, type AppareilSynchro, type EtatSynchro } from '../lib/synchro'
import type { Tone } from '../lib/models'
import { Button, Meter, StatusDot } from './ui'

const quand = (t: number | null | undefined) => {
  if (!t) return 'jamais'
  const s = Math.round((Date.now() - t) / 1000)
  if (s < 10) return 'à l’instant'
  if (s < 60) return `il y a ${s} s`
  if (s < 3600) return `il y a ${Math.round(s / 60)} min`
  if (s < 86400) return `il y a ${Math.round(s / 3600)} h`
  return new Date(t).toLocaleDateString('fr-FR', { day: 'numeric', month: 'short' })
}
const mo = (o: number) => (o / 1048576).toLocaleString('fr-FR', { maximumFractionDigits: o < 10 * 1048576 ? 1 : 0 })
const pluriel = (n: number, un: string, plusieurs = `${un}s`) => `${n} ${n > 1 ? plusieurs : un}`
const VOIES = { maison: 'à la maison', internet: 'par Internet', tor: 'par Tor' } as const

function etatLisible(e: EtatSynchro, permisParLePc?: boolean): { tone: Tone; texte: string } {
  const c = e.client
  if (permisParLePc === false || c.etat === 'permission')
    return { tone: 'danger', texte: 'Le PC ne le permet pas encore : sur le PC, Réglages → Accès depuis le téléphone → « Synchroniser les conversations et fichiers » sous le nom de ce Mac.' }
  switch (c.etat) {
    case 'a-jour':
      return { tone: 'success', texte: `À jour${c.voie ? ` · ${VOIES[c.voie]}` : ''}` }
    case 'synchro':
      return { tone: 'accent', texte: `Synchronisation en cours${c.voie ? ` ${VOIES[c.voie]}` : ''}…` }
    case 'hors-ligne':
      return { tone: 'neutral', texte: 'PC injoignable pour l’instant : les changements attendent ici et partiront dès qu’il répondra.' }
    case 'revoque':
      return { tone: 'danger', texte: 'Le PC a retiré l’accès de cet ordinateur : jumelez-le à nouveau.' }
    case 'ancien':
      return { tone: 'danger', texte: 'Le PC ne sait pas encore synchroniser : mettez Lumen à jour sur le PC.' }
    case 'erreur':
      return { tone: 'danger', texte: 'Erreur (voir ci-dessous) : nouvel essai automatique.' }
    default:
      return { tone: 'neutral', texte: 'En attente du PC…' }
  }
}

/** Limites : taille d'un fichier joint, débit loin de la maison (les mêmes réglages des deux côtés). */
function Limites({ e }: { e: EtatSynchro }) {
  const [max, setMax] = useState(String(e.reglages.maxFichierMo))
  const [debit, setDebit] = useState(String(e.reglages.debitKoS))
  const change = Number(max) !== e.reglages.maxFichierMo || Number(debit) !== e.reglages.debitKoS
  const enregistrer = async () => {
    try {
      await reglerSynchro({ maxFichierMo: Number(max) || e.reglages.maxFichierMo, debitKoS: Number(debit) || e.reglages.debitKoS })
      toast('Réglages de la synchronisation enregistrés', 'success')
    } catch (err) {
      toast((err as Error).message, 'danger')
    }
  }
  return (
    <div className="field-row" style={{ flexWrap: 'wrap', gap: 8 }}>
      <span className="caption muted">Fichiers joints jusqu’à</span>
      <input className="input mono" style={{ flex: '0 0 72px' }} inputMode="numeric" value={max} onChange={(ev) => setMax(ev.target.value.replace(/\D/g, ''))} aria-label="Taille maximale d’un fichier joint (Mo)" />
      <span className="caption muted">Mo · débit loin de la maison</span>
      <input className="input mono" style={{ flex: '0 0 84px' }} inputMode="numeric" value={debit} onChange={(ev) => setDebit(ev.target.value.replace(/\D/g, ''))} aria-label="Débit maximal loin de la maison (Ko/s)" />
      <span className="caption muted">Ko/s</span>
      <Button small disabled={!change} onClick={() => void enregistrer()}>
        Enregistrer
      </Button>
    </div>
  )
}

function BoutonMaintenant({ label = 'Synchroniser maintenant' }: { label?: string }) {
  const [occupe, setOccupe] = useState(false)
  return (
    <Button
      small
      variant="ghost"
      icon={RefreshCw}
      disabled={occupe}
      onClick={() => {
        setOccupe(true)
        void synchroniserMaintenant()
          .catch((err: Error) => toast(err.message, 'danger'))
          .finally(() => setOccupe(false))
      }}
    >
      {occupe ? 'Synchronisation…' : label}
    </Button>
  )
}

/** Réglages → PC distant, PC jumelé : la synchronisation avec lui. `permis` : ce que dit le PC (/v1/etat). */
export function SynchroPcDistant({ permis }: { permis?: boolean }) {
  const e = useSynchro()
  const [occupe, setOccupe] = useState(false)
  if (!e) return <p className="caption muted">Synchronisation : chargement…</p>
  const c = e.client
  const actif = e.reglages.actif
  const lisible = etatLisible(e, permis)
  const basculer = async () => {
    setOccupe(true)
    try {
      await reglerSynchro({ actif: !actif })
      toast(actif ? 'Synchronisation arrêtée : rien n’est effacé, de part et d’autre' : 'Synchronisation activée', 'success')
    } catch (err) {
      toast((err as Error).message, 'danger')
    } finally {
      setOccupe(false)
    }
  }
  const t = c.transfert
  const conflits = e.conflits
  return (
    <>
      <button type="button" className="toggle-row" onClick={() => void basculer()} aria-pressed={actif} disabled={occupe}>
        <span className="toggle-text">
          <span className="label-sm">
            {actif ? <StatusDot tone={lisible.tone} /> : null} Synchroniser les conversations et fichiers avec ce PC
          </span>
          <span className="caption muted">
            {actif
              ? 'Conversations, projets, fichiers et images joints, mémoire : ce qui est écrit sur l’un se retrouve sur l’autre, dans les deux sens. Par la même connexion chiffrée que les modèles, sans service tiers. Une suppression passe par la corbeille (30 jours) ; en cas de conflit, la version la plus récente gagne et l’autre va à la corbeille.'
              : 'Désactivée : les conversations de ce Mac et celles du PC restent chacune de son côté.'}
          </span>
        </span>
        <span className={`switch${actif ? ' is-on' : ''}`}>
          <i />
        </span>
      </button>
      {actif ? (
        <>
          <div className="field-row" style={{ alignItems: 'flex-start' }}>
            <span className="toggle-text">
              <span className={`caption ${lisible.tone === 'danger' ? 'danger' : 'muted'}`}>{lisible.texte}</span>
              <span className="caption muted">
                Dernière synchronisation : {quand(c.derniere)} · {pluriel(c.attente.envoi, 'élément')} à envoyer · {pluriel(c.attente.reception, 'élément')} à recevoir · {c.envoyes} envoyés, {c.recus} reçus
              </span>
              {t ? (
                <>
                  <span className="caption muted">
                    Fichier joint {t.sens === 'envoi' ? 'envoyé au PC' : 'reçu du PC'} : {mo(t.octets)} / {mo(t.total)} Mo
                  </span>
                  <Meter value={t.total ? t.octets / t.total : 0} tone="info" />
                </>
              ) : null}
              {/* PC injoignable : le détail est déjà affiché par la connexion au PC, juste au-dessus */}
              {c.erreur && c.etat !== 'permission' && c.etat !== 'hors-ligne' ? <span className="caption danger">{c.erreur}</span> : null}
              {c.trop ? (
                <span className="caption muted">
                  {pluriel(c.trop, 'fichier joint plus gros', 'fichiers joints plus gros')} que la limite {c.trop > 1 ? 'restent' : 'reste'} sur leur ordinateur (l’autre garde
                  une marque à leur place).
                </span>
              ) : null}
              {conflits.length ? (
                <span className="caption muted" title={conflits.map((x) => `${new Date(x.quand).toLocaleString('fr-FR')} · ${x.titre} · ${x.gagnant === 'ici' ? 'version d’ici gardée' : 'version de l’autre gardée'}`).join('\n')}>
                  {pluriel(conflits.length, 'conflit résolu', 'conflits résolus')} (dernier : « {conflits[0].titre} », {quand(conflits[0].quand)}) : la version la plus ancienne est dans la
                  corbeille, gardée 30 jours ({e.corbeille}).
                </span>
              ) : null}
            </span>
            <BoutonMaintenant />
          </div>
          <Limites e={e} />
        </>
      ) : null}
    </>
  )
}

/** Case du jumelage (Réglages → PC distant) : demander au PC la permission de synchroniser. */
export function CaseSynchroJumelage({ coche, surChange }: { coche: boolean; surChange: (v: boolean) => void }) {
  return (
    <button type="button" className="toggle-row" onClick={() => surChange(!coche)} aria-pressed={coche}>
      <span className="toggle-text">
        <span className="label-sm">Synchroniser aussi les conversations et fichiers</span>
        <span className="caption muted">
          {coche
            ? 'Le PC donnera à ce Mac la permission de synchroniser (retirable sur le PC) : conversations, projets, fichiers joints et mémoire, dans les deux sens.'
            : 'Non (par défaut) : seuls les modèles du PC servent ici. Activable plus tard, ici et sur le PC.'}
        </span>
      </span>
      <span className={`switch${coche ? ' is-on' : ''}`}>
        <i />
      </span>
    </button>
  )
}

type AppareilPc = { id: string; nom: string; synchro?: boolean; synchroEtat?: AppareilSynchro }

async function permission<E>(id: string, synchro: boolean): Promise<E> {
  const r = await fetch('/distant/permission', { method: 'POST', headers: { 'x-lumen-distant': '1', 'Content-Type': 'application/json' }, body: JSON.stringify({ id, synchro }) })
  const json = (await r.json().catch(() => ({}))) as E & { error?: string }
  if (!r.ok) throw new Error(json.error ?? `Erreur ${r.status}`)
  return json
}

/** Réglages → Accès depuis le téléphone, sous un ordinateur jumelé (côté PC). */
export function SynchroAppareil<E>({ a, surEtat }: { a: AppareilPc; surEtat: (e: E) => void }) {
  const [confirmer, setConfirmer] = useState(false)
  const e = useSynchro()
  const s = a.synchroEtat
  const permettre = async (v: boolean) => {
    setConfirmer(false)
    try {
      surEtat(await permission<E>(a.id, v))
      relireSynchro()
      toast(v ? `« ${a.nom} » peut synchroniser les conversations et fichiers avec cet ordinateur` : `« ${a.nom} » ne synchronise plus rien avec cet ordinateur`, 'success')
    } catch (err) {
      toast((err as Error).message, 'danger')
    }
  }
  return (
    <>
      <button type="button" className="toggle-row" onClick={() => (a.synchro ? void permettre(false) : setConfirmer(true))} aria-pressed={!!a.synchro}>
        <span className="toggle-text">
          <span className="label-sm">
            {a.synchro && s?.attente ? <StatusDot tone="success" /> : null} Synchroniser les conversations et fichiers avec « {a.nom} »
          </span>
          <span className="caption muted">
            {a.synchro
              ? 'Permis : conversations, projets, fichiers joints et mémoire se retrouvent sur les deux ordinateurs (une suppression passe par la corbeille, 30 jours).'
              : 'Non permis (par défaut) : rien de ce qui est écrit ici ne part vers lui.'}
          </span>
        </span>
        <span className={`switch${a.synchro ? ' is-on' : ''}`}>
          <i />
        </span>
      </button>
      {confirmer && !a.synchro ? (
        <div className="field-row" style={{ alignItems: 'flex-start' }}>
          <span className="toggle-text">
            <span className="caption danger">
              « {a.nom} » recevra une copie de toutes vos conversations, projets, fichiers joints et souvenirs, et ce qu’il y change arrivera ici
              (suppressions comprises, toujours par la corbeille), y compris depuis Internet ou par Tor si ces accès sont activés. Retirez cette
              permission quand vous voulez : rien n’est effacé de part et d’autre.
            </span>
            <span>
              <Button small variant="danger" onClick={() => void permettre(true)}>
                Permettre
              </Button>{' '}
              <Button small variant="ghost" onClick={() => setConfirmer(false)}>
                Annuler
              </Button>
            </span>
          </span>
        </div>
      ) : null}
      {a.synchro ? (
        <div className="field-row" style={{ alignItems: 'flex-start' }}>
          <span className="toggle-text">
            <span className="caption muted">
              {s?.attente ? 'En ligne : il reçoit chaque changement dès qu’il est fait. ' : ''}Dernière synchronisation : {quand(s?.derniere)}
              {s ? ` · ${s.recus} reçus de lui, ${s.envoyes} envoyés` : ''}
            </span>
            {s?.erreur ? <span className="caption danger">{s.erreur}</span> : null}
            {e?.conflits.length ? (
              <span className="caption muted">
                {pluriel(e.conflits.length, 'conflit résolu', 'conflits résolus')} : la version la plus ancienne est dans la corbeille ({e.corbeille}).
              </span>
            ) : null}
          </span>
          <BoutonMaintenant />
        </div>
      ) : null}
      {a.synchro && e ? <Limites e={e} /> : null}
    </>
  )
}

/** Conversation (ou autre élément) venue de l'autre ordinateur : petite icône discrète, son nom au survol. */
export function IconeVenue({ id, collection = 'conversations' }: { id: string; collection?: string }) {
  const nom = useVenues(collection)[id]
  if (!nom) return null
  return (
    <span title={`Venue de « ${nom} »`} aria-label={`Venue de ${nom}`} style={{ display: 'grid', placeItems: 'center', flexShrink: 0, color: 'var(--text-tertiary)' }}>
      <Laptop size={12} strokeWidth={1.6} />
    </span>
  )
}
