"""Post-hoc linear state probe over exported descriptors (no torch)."""
import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    parser = argparse.ArgumentParser(description='Linear state probe')
    parser.add_argument('--npz', required=True)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--output', default='')
    args = parser.parse_args()

    data = np.load(args.npz, allow_pickle=True)
    X = np.asarray(data['feat'], dtype=np.float64)
    state = np.asarray(data['state']).astype(int)
    pid = np.asarray(data['pid'])
    if not np.isfinite(X).all():
        raise ValueError('non-finite descriptor values')
    if len(np.unique(state)) != 2:
        raise ValueError('state must contain two classes, got {}'.format(np.unique(state)))

    gkf = GroupKFold(n_splits=args.folds)
    bas, aucs = [], []
    oof = np.zeros(len(state), dtype=int)
    for tr, te in gkf.split(X, state, groups=pid):
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight='balanced', solver='lbfgs'))
        clf.fit(X[tr], state[tr])
        pred = clf.predict(X[te])
        prob = clf.predict_proba(X[te])[:, 1]
        oof[te] = pred
        bas.append(balanced_accuracy_score(state[te], pred))
        aucs.append(roc_auc_score(state[te], prob))

    result = {
        'n': int(len(state)),
        'walk': int((state == 0).sum()),
        'cycle': int((state == 1).sum()),
        'bal_acc_mean': float(np.mean(bas)),
        'bal_acc_std': float(np.std(bas)),
        'auc_mean': float(np.mean(aucs)),
        'auc_std': float(np.std(aucs)),
        'oof_bal_acc': float(balanced_accuracy_score(state, oof)),
        'oof_auc': float(roc_auc_score(state, oof)),
        'npz': args.npz,
    }
    print(json.dumps(result, indent=2))
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()