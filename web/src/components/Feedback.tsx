import { useEffect, useId, useRef, useState } from 'react';
import { sendFeedback } from '../api/client';
import { ThumbDown, ThumbUp } from './Icons';

type Rating = 1 | -1;
type Status = { kind: 'idle' } | { kind: 'saving' } | { kind: 'saved'; what: 'rating' | 'note' } | { kind: 'error'; message: string };

interface Props {
  queryId: string;
  target: 'answer' | 'passage';
  chunkId?: string;
  /** Names the thing being rated for screen readers, e.g. "passage 3". */
  subject: string;
  /** Visible question before the thumbs. */
  prompt?: string;
  /** 'ghost' is the quieter style used on passage cards. */
  variant?: 'solid' | 'ghost';
  /** Rate down and open the note at once (the refusal card's "Tell us"). */
  startNegative?: boolean;
}

/**
 * Thumbs with optimistic UI: the choice shows at once and rolls back if the
 * POST fails. Rating again overwrites server-side, so changing it is just
 * another POST.
 */
export function Feedback({ queryId, target, chunkId, subject, prompt, variant = 'solid', startNegative }: Props) {
  const [rating, setRating] = useState<Rating | null>(null);
  const [status, setStatus] = useState<Status>({ kind: 'idle' });
  const [noteOpen, setNoteOpen] = useState(false);
  const [note, setNote] = useState('');
  const seq = useRef(0);
  const noteRef = useRef<HTMLTextAreaElement>(null);
  const noteId = useId();

  const post = async (r: Rating, comment: string | undefined, rollback: Rating | null, what: 'rating' | 'note') => {
    const mine = ++seq.current;
    setStatus({ kind: 'saving' });
    try {
      await sendFeedback({ query_id: queryId, target, chunk_id: chunkId, rating: r, comment: comment || undefined });
      if (mine === seq.current) setStatus({ kind: 'saved', what });
    } catch (err) {
      if (mine !== seq.current) return;
      setRating(rollback);
      setStatus({ kind: 'error', message: err instanceof Error ? err.message : 'Not saved.' });
    }
  };

  const rate = (r: Rating) => {
    if (r === rating) return;
    const prev = rating;
    setRating(r);
    void post(r, note.trim() || undefined, prev, 'rating');
  };

  const started = useRef(false);
  useEffect(() => {
    if (!startNegative || started.current) return;
    started.current = true;
    rate(-1);
    setNoteOpen(true);
  }, [startNegative]);

  useEffect(() => {
    if (noteOpen) noteRef.current?.focus();
  }, [noteOpen]);

  const statusText =
    status.kind === 'saving'
      ? 'Saving…'
      : status.kind === 'saved'
        ? status.what === 'note'
          ? 'Note sent. Thanks.'
          : 'Saved.'
        : status.kind === 'error'
          ? `Not saved. ${status.message}`
          : '';

  return (
    <div className={`feedback feedback-${variant}`}>
      <div className="feedback-row">
        {prompt && <span className="feedback-prompt">{prompt}</span>}
        <div className="thumbs" role="group" aria-label={`Rate ${subject}`}>
          <button type="button" className="thumb" aria-pressed={rating === 1} onClick={() => rate(1)} aria-label={`${subject}: helpful`}>
            <ThumbUp />
          </button>
          <button type="button" className="thumb" aria-pressed={rating === -1} onClick={() => rate(-1)} aria-label={`${subject}: not helpful`}>
            <ThumbDown />
          </button>
        </div>
        {(variant === 'solid' || rating !== null) && !noteOpen && (
          <button type="button" className="link-btn" onClick={() => setNoteOpen(true)}>
            Add a note
          </button>
        )}
        <span className={`feedback-status${status.kind === 'error' ? ' is-error' : ''}`} role="status" aria-live="polite">
          {statusText}
        </span>
      </div>
      {noteOpen && (
        <form
          className="note"
          onSubmit={(e) => {
            e.preventDefault();
            if (note.trim() && rating !== null) void post(rating, note.trim(), rating, 'note');
          }}
        >
          <label htmlFor={noteId} className="note-label">
            {rating === null ? 'Pick thumbs up or down, then add your note.' : rating === 1 ? 'What made it useful?' : 'What was wrong or missing?'}
          </label>
          <textarea id={noteId} ref={noteRef} rows={3} maxLength={1000} value={note} onChange={(e) => setNote(e.target.value)} />
          <div className="note-actions">
            <span className="note-count mono">{note.length}/1000</span>
            <button type="button" className="btn btn-ghost" onClick={() => setNoteOpen(false)}>
              Cancel
            </button>
            <button type="submit" className="btn btn-primary btn-small" disabled={!note.trim() || rating === null || status.kind === 'saving'}>
              Send note
            </button>
          </div>
        </form>
      )}
    </div>
  );
}
