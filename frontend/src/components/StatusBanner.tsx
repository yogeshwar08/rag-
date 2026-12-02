import { AlertCircle, CheckCircle2, Info, Loader2 } from 'lucide-react';

interface StatusBannerProps {
  variant: 'info' | 'success' | 'warning' | 'error' | 'loading';
  title: string;
  message: string;
}

const STYLES = {
  info: {
    box: 'bg-sky-50 border-sky-200 text-sky-900',
    icon: Info,
    iconColor: 'text-sky-600',
  },
  success: {
    box: 'bg-emerald-50 border-emerald-200 text-emerald-900',
    icon: CheckCircle2,
    iconColor: 'text-emerald-600',
  },
  warning: {
    box: 'bg-amber-50 border-amber-200 text-amber-900',
    icon: AlertCircle,
    iconColor: 'text-amber-600',
  },
  error: {
    box: 'bg-rose-50 border-rose-200 text-rose-900',
    icon: AlertCircle,
    iconColor: 'text-rose-600',
  },
  loading: {
    box: 'bg-indigo-50 border-indigo-200 text-indigo-900',
    icon: Loader2,
    iconColor: 'text-indigo-600 animate-spin',
  },
};

export default function StatusBanner({ variant, title, message }: StatusBannerProps) {
  const style = STYLES[variant];
  const Icon = style.icon;

  return (
    <div className={`rounded-xl border px-4 py-3.5 flex items-start gap-3 ${style.box}`}>
      <Icon className={`w-5 h-5 shrink-0 mt-0.5 ${style.iconColor}`} />
      <div className="text-sm">
        <p className="font-semibold">{title}</p>
        <p className="mt-0.5 text-xs opacity-90 leading-relaxed">{message}</p>
      </div>
    </div>
  );
}
