import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split , cross_val_score


def tune_model(X, y):

    def objective(trial):

        params = {'n_estimators': trial.suggest_int('n_estimators',100, 1000) ,
                  'max_depth': trial.suggest_int('max_depth', 3, 30) ,
                  'min_samples_split': trial.suggest_int('min_samples_split', 2, 20), 
                  'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10), 
                  'max_features': trial.suggest_categorical('max_features', ['sqrt','log2', None]),
                  'random_state':42 ,
                  'n_jobs':-1
                  }
        
        model = RandomForestClassifier(**params)

        scores = cross_val_score(
            model ,
            X , 
            y , 
            cv=3,
            scoring='recall'
        )

        return scores.mean()
    
    study = optuna.create_study(
        direction='maximize'
    )

    study.optimize(
        objective,
        n_trials=20
    )

    print('Best Params :', study.best_params)
    print('Best Recall :', study.best_value)

    return study.best_params