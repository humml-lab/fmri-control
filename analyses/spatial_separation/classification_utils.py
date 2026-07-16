import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture


def random_split(data, classes, train_test_split=0.75):
    np.random.seed(42)
    permutation = np.random.permutation(len(data))
    data = data[permutation]
    classes = classes[permutation]

    split = int(len(data) * train_test_split)
    train_data, test_data = data[:split], data[split:]
    train_classes, test_classes = classes[:split], classes[split:]

    return train_data, train_classes, test_data, test_classes

def chron_block_split(data, classes, train_test_split=0.75, n_blocks_per_class=5):
    np.random.seed(42)
    unique_classes = np.unique(classes)
    train_data, test_data, train_classes, test_classes = [], [], [], []
    for cls in unique_classes:
        cls_data = data[classes == cls]
        n_samples = len(cls_data)
        block_size = n_samples // n_blocks_per_class
        blocks = [cls_data[i:i + block_size] for i in range(0, n_samples, block_size)]
        np.random.shuffle(blocks)
        split_idx = int(len(blocks) * train_test_split)
        train_blocks = blocks[:split_idx]
        test_blocks = blocks[split_idx:]
        train_data.append(np.concatenate(train_blocks))
        test_data.append(np.concatenate(test_blocks))
        train_classes.append(np.full(len(train_data[-1]), cls))
        test_classes.append(np.full(len(test_data[-1]), cls))
    
    return np.concatenate(train_data), np.concatenate(train_classes), np.concatenate(test_data), np.concatenate(test_classes)
    
def chron_split(data, classes, train_test_split=0.75):
    unique_classes = np.unique(classes)
    train_data, test_data, train_classes, test_classes = [], [], [], []
    for cls in unique_classes:
        cls_data = data[classes == cls]
        split_idx = int(len(cls_data) * train_test_split)
        train_data.append(cls_data[:split_idx])
        test_data.append(cls_data[split_idx:])
        train_classes.append(np.full(split_idx, cls))
        test_classes.append(np.full(len(cls_data) - split_idx, cls))
    
    return np.concatenate(train_data), np.concatenate(train_classes), np.concatenate(test_data), np.concatenate(test_classes)

def perform_cross_validation(data: np.array, classes: np.array, classifier: str, train_test_split=0.75, use_chron_split=False, n_poly_features=None) -> (object, float, np.array, np.array, np.array, np.array):
    if not use_chron_split:
        train_data, train_classes, test_data, test_classes = random_split(data, classes, train_test_split)
    else:
        train_data, train_classes, test_data, test_classes = chron_split(data, classes, train_test_split)

    match classifier:
        case "lda":
            pipeline = Pipeline(
                [('scaler', StandardScaler()), ('lda', LinearDiscriminantAnalysis())])
            param_grid = {'lda__solver': ['lsqr', 'eigen'], 'lda__shrinkage': [
                None, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]}
            grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='accuracy')

            grid_search.fit(train_data, train_classes)
            best_params = grid_search.best_params_
            best_clf = grid_search.best_estimator_
            validation_score = grid_search.cv_results_[
                "mean_test_score"][grid_search.best_index_]

            test_score = accuracy_score(test_classes, best_clf.predict(test_data))

        case "svm":
            pipeline = Pipeline([('scaler', StandardScaler()), ('svm', SVC(random_state=42))])
            param_grid = [
                {'svm__C': [0.01, 0.1, 1, 10, 100], 'svm__kernel': [
                    'poly'], 'svm__degree': [2, 3, 4, 5]},
                {'svm__C': [0.01, 0.1, 1, 10, 100], 'svm__kernel': ['rbf']},
            ]
            grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='accuracy')

            grid_search.fit(train_data, train_classes)
            best_params = grid_search.best_params_
            best_clf = grid_search.best_estimator_
            validation_score = grid_search.cv_results_[
                "mean_test_score"][grid_search.best_index_]

            test_score = accuracy_score(test_classes, best_clf.predict(test_data))

        case "gmm":
            param_grid = {
                "n_components": [6],#2, 4, 8
                "covariance_type": ["full",]# "diag"
            }
            skf = StratifiedKFold(n_splits=5)
            best_params = None
            validation_score = -np.inf

            def fit_gmms(x, y, n_components, covariance_type):
                gmm0 = GaussianMixture(
                    n_components=n_components,
                    covariance_type=covariance_type,
                    random_state=42
                )
                gmm1 = GaussianMixture(
                    n_components=n_components,
                    covariance_type=covariance_type,
                    random_state=42
                )
                gmm0.fit(x[y == 0])
                gmm1.fit(x[y == 1])
                return gmm0, gmm1

            def predict_gmms(gmm0, gmm1, x):
                score0 = gmm0.score_samples(x)
                score1 = gmm1.score_samples(x)
                return (score1 > score0).astype(int)

            for n_components in param_grid["n_components"]:
                for covariance_type in param_grid["covariance_type"]:
                    fold_scores = []
                    for train_idx, val_idx in skf.split(train_data, train_classes):
                        x_train, x_val = train_data[train_idx], train_data[val_idx]
                        y_train, y_val = train_classes[train_idx], train_classes[val_idx]
                        scaler = StandardScaler()
                        x_train = scaler.fit_transform(x_train)
                        x_val = scaler.transform(x_val)
                        gmm0, gmm1 = fit_gmms(
                            x_train, y_train, n_components, covariance_type)
                        preds = predict_gmms(gmm0, gmm1, x_val)
                        fold_scores.append(accuracy_score(y_val, preds))

                    mean_score = float(np.mean(fold_scores))
                    if mean_score > validation_score:
                        validation_score = mean_score
                        best_params = {
                            "n_components": n_components,
                            "covariance_type": covariance_type
                        }

            scaler = StandardScaler()
            train_data_scaled = scaler.fit_transform(train_data)
            test_data_scaled = scaler.transform(test_data)

            gmm0, gmm1 = fit_gmms(
                train_data_scaled,
                train_classes,
                best_params["n_components"],
                best_params["covariance_type"]
            )

            test_preds = predict_gmms(gmm0, gmm1, test_data_scaled)
            test_score = accuracy_score(test_classes, test_preds)
            best_clf = (scaler, gmm0, gmm1)
            
        case "poly_logreg":
            # Create polynomial features of degree 3
            poly = PolynomialFeatures(degree=3, include_bias=False)
            train_data_poly_full = poly.fit_transform(train_data)
            test_data_poly_full = poly.transform(test_data)
            
            # Select subset of features if n_poly_features is specified
            if n_poly_features is not None:
                n_original = train_data.shape[1]
                # First n_original features are linear terms, rest are polynomial
                if n_poly_features <= n_original:
                    # Only use some linear terms
                    feature_indices = list(range(n_poly_features))
                else:
                    # Use all linear terms + some polynomial terms
                    n_poly_to_add = n_poly_features - n_original
                    feature_indices = list(range(n_original)) + list(range(n_original, n_original + n_poly_to_add))
                
                train_data_poly = train_data_poly_full[:, feature_indices]
                test_data_poly = test_data_poly_full[:, feature_indices]
            else:
                train_data_poly = train_data_poly_full
                test_data_poly = test_data_poly_full
            
            # Scale again after polynomial expansion
            scaler = StandardScaler()
            train_data_poly_scaled = scaler.fit_transform(train_data_poly)
            test_data_poly_scaled = scaler.transform(test_data_poly)
            
            # Use simpler parameter grid with L2 regularization
            param_grid = {
                'C': [0.001, 0.01, 0.1, 1, 10, 100, 1000],
                'penalty': ['l2'],
                'solver': ['lbfgs']
            }
            
            best_params = None
            validation_score = -np.inf
            
            # Manual cross-validation
            skf = StratifiedKFold(n_splits=5, shuffle=False)
            
            for C in param_grid['C']:
                fold_scores = []
                for train_idx, val_idx in skf.split(train_data_poly_scaled, train_classes):
                    X_train_fold = train_data_poly_scaled[train_idx]
                    X_val_fold = train_data_poly_scaled[val_idx]
                    y_train_fold = train_classes[train_idx]
                    y_val_fold = train_classes[val_idx]
                    
                    clf = LogisticRegression(
                        C=C, 
                        penalty='l2', 
                        solver='lbfgs',
                        max_iter=2000,
                        random_state=42
                    )
                    clf.fit(X_train_fold, y_train_fold)
                    fold_scores.append(accuracy_score(y_val_fold, clf.predict(X_val_fold)))
                
                mean_score = np.mean(fold_scores)
                if mean_score > validation_score:
                    validation_score = mean_score
                    best_params = {
                        'C': C, 
                        'n_poly_features': n_poly_features if n_poly_features else train_data_poly.shape[1],
                        'penalty': 'l2', 
                        'solver': 'lbfgs'
                    }
            
            # Train final model with best parameters
            best_clf = LogisticRegression(
                C=best_params['C'],
                penalty='l2',
                solver='lbfgs',
                max_iter=2000,
                random_state=42
            )
            best_clf.fit(train_data_poly_scaled, train_classes)
            
            # Store the pipeline components for later use
            best_clf = (poly, scaler, best_clf, feature_indices if n_poly_features else None)
            
            test_score = accuracy_score(test_classes, best_clf[2].predict(test_data_poly_scaled))

    discriminative_scores, most_discriminative_units = get_discriminative_scores(
        train_data, train_classes)
    return best_clf, best_params, validation_score, test_score, discriminative_scores, most_discriminative_units


def get_discriminative_scores(data, classes):
    means = np.array([data[classes == i].mean(axis=0)
                     for i in np.unique(classes)])
    vars = np.array([data[classes == i].var(axis=0)
                    for i in np.unique(classes)])
    pairwise_mean_diff = np.abs(
        means[:, np.newaxis, :] - means[np.newaxis, :, :])
    pairwise_var_diff = np.sqrt(
        vars[:, np.newaxis, :] + vars[np.newaxis, :, :])
    discriminative_scores = pairwise_mean_diff / pairwise_var_diff
    discriminative_scores = discriminative_scores / \
        (np.sum(np.abs(discriminative_scores), axis=2, keepdims=True) + 1e-10)
    most_discriminative_units = np.flip(np.unravel_index(np.argsort(
        discriminative_scores, axis=None), discriminative_scores.shape)[-1])
    most_discriminative_units = most_discriminative_units[np.sort(
        np.unique(most_discriminative_units, return_index=True)[1])]
    return discriminative_scores, most_discriminative_units
